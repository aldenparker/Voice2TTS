//! Audio, as a value.
//!
//! Samples with their rate attached, and nothing else. This lives in `core`
//! rather than in `audio` because `models` produces it and `audio` consumes it,
//! and neither may depend on the other — a shared type in the crate below them
//! is the only shape that works, and it is also the honest one: a buffer of
//! samples is data, not a device.
//!
//! # Why the rate travels with the samples
//!
//! In 0.7 it did not. A `list[float]` came out of Piper at 22.05 kHz, went into
//! a mixer that assumed 48 kHz, and the result was a voice speaking at half
//! speed with nothing anywhere reporting a fault. Every stage that touched
//! audio had its own idea of the rate, and they were only ever checked by
//! reading the code.
//!
//! Here the rate is not optional and not separate. A function taking [`Pcm`]
//! cannot be handed samples whose rate it has to guess.

use std::time::Duration;

use nutype::nutype;

/// Samples per second.
///
/// Rung 3 of the ladder in [`crate::units`]. The bounds are the range real
/// devices and models actually use: telephone-band capture at the bottom,
/// studio rates at the top. Zero is the interesting one — it reaches a divide
/// in every duration calculation there is.
#[nutype(
    validate(greater_or_equal = 8000, less_or_equal = 192_000),
    derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        Eq,
        PartialOrd,
        Ord,
        Hash,
        Display,
        Default,
        Serialize,
        Deserialize,
        TryFrom
    ),
    default = 16000
)]
pub struct SampleRate(u32);

impl SampleRate {
    /// What every Whisper model expects, without exception.
    ///
    /// Named rather than written as `16000` at each of the nine places that
    /// need it, because the day one of them says `16_000` and another says
    /// `1600` is the day somebody spends an afternoon on it.
    ///
    /// Not a `const`: `nutype`'s constructor is not one, and that is the price
    /// of having no other way in. The fallback is [`SampleRate::default`],
    /// which is the same 16 kHz — so even an impossible failure here cannot
    /// produce a rate anybody has to debug.
    #[must_use]
    pub fn recognition() -> Self {
        Self::try_new(16_000).unwrap_or_default()
    }
}

/// A block of single-channel audio that knows its own rate.
///
/// Mono throughout. Every model here takes mono, every microphone is mixed down
/// to mono on capture, and carrying a channel count that is always one is a
/// field four functions have to check and none can act on.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Pcm {
    samples: Vec<f32>,
    rate: SampleRate,
}

impl Pcm {
    /// Take ownership of some samples at a known rate.
    #[must_use]
    pub const fn new(samples: Vec<f32>, rate: SampleRate) -> Self {
        Self { samples, rate }
    }

    /// No audio at all, at a rate. Distinct from "audio that happens to be
    /// silent" — this has no samples, and the difference matters to a caller
    /// deciding whether anything was captured.
    #[must_use]
    pub const fn empty(rate: SampleRate) -> Self {
        Self {
            samples: Vec::new(),
            rate,
        }
    }

    /// The samples.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The samples, taken.
    #[must_use]
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Samples per second.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// Whether there is anything here at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// How long this takes to play.
    #[must_use]
    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(
            f64::from(self.len_u32()) / f64::from(self.rate.into_inner()),
        )
    }

    /// The loudest absolute sample, or zero when there are none.
    ///
    /// Used to tell "the microphone is muted" from "nobody is talking", which
    /// 0.7 reported identically.
    #[must_use]
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max)
    }

    /// Whether every sample is a real number.
    ///
    /// A NaN reaches the sound card as silence with nothing reporting a fault,
    /// which is the shape of failure this codebase exists to remove. Synthesis
    /// checks this before handing anything on.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.samples.iter().copied().all(f32::is_finite)
    }

    /// The sample count, saturating rather than wrapping on a buffer no machine
    /// could hold.
    fn len_u32(&self) -> u32 {
        u32::try_from(self.samples.len()).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(hz: u32) -> SampleRate {
        SampleRate::try_new(hz).expect("a legal rate")
    }

    #[test]
    fn a_rate_of_zero_cannot_be_held() {
        assert!(SampleRate::try_new(0).is_err(), "it reaches a divide");
        assert_eq!(SampleRate::recognition().into_inner(), 16_000);
    }

    #[test]
    fn duration_follows_the_rate_it_was_given() {
        let one_second = Pcm::new(vec![0.0; 22_050], rate(22_050));
        assert_eq!(one_second.duration(), Duration::from_secs(1));

        // The 0.7 bug: the same samples at a different rate are a different
        // length, and nothing in a bare `list[float]` could say so.
        let same_samples_wrong_rate = Pcm::new(vec![0.0; 22_050], rate(44_100));
        assert_eq!(
            same_samples_wrong_rate.duration(),
            Duration::from_millis(500)
        );
    }

    #[test]
    fn empty_is_not_the_same_as_silent() {
        let nothing = Pcm::empty(rate(16_000));
        let silence = Pcm::new(vec![0.0; 16_000], rate(16_000));
        assert!(nothing.is_empty());
        assert!(!silence.is_empty(), "silence is a second of audio");
        assert_eq!(nothing.duration(), Duration::ZERO);
    }

    #[test]
    fn peak_tells_muted_from_quiet() {
        let muted = Pcm::new(vec![0.0; 100], rate(16_000));
        let quiet = Pcm::new(vec![0.01, -0.02, 0.015], rate(16_000));
        assert!(muted.peak() < f32::EPSILON);
        assert!(quiet.peak() > 0.0);
    }

    #[test]
    fn a_nan_is_visible_rather_than_silent() {
        let bad = Pcm::new(vec![0.1, f32::NAN, 0.2], rate(16_000));
        assert!(!bad.is_finite(), "this reaches the card as silence");
        assert!(Pcm::new(vec![0.1, 0.2], rate(16_000)).is_finite());
    }
}
