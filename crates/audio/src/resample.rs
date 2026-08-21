//! Changing the sample rate, deliberately and in one place.
//!
//! Three rates meet in this app and none of them agree. Devices open at 44.1 or
//! 48 kHz because that is what the hardware does. Whisper needs exactly 16 kHz.
//! Each Piper voice produces its own — 22.05 kHz for a medium voice, 16 or
//! 24 kHz for others.
//!
//! # Why this is not done implicitly
//!
//! In 0.7 nothing carried its rate, so a conversion could be forgotten and the
//! result was audible but not obviously wrong: a voice at half speed, or a
//! recogniser hearing a chipmunk. [`voice2tts_core::pcm::Pcm`] carries the rate,
//! the recogniser *refuses* audio at the wrong one, and converting is an
//! explicit call somebody wrote on purpose.

use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use voice2tts_core::pcm::{Pcm, SampleRate};

/// How many frames the resampler is handed at a time.
///
/// Whole-clip conversion, so this is a memory-versus-overhead knob rather than
/// a latency one. A thousand frames is well under a tenth of a second at every
/// rate here.
const CHUNK: usize = 1024;

/// Why audio could not be converted.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ResampleFault {
    /// The resampler would not accept the ratio between the two rates.
    #[error("cannot convert {from} Hz to {to} Hz: {why}")]
    Impossible {
        /// What went in.
        from: u32,
        /// What was asked for.
        to: u32,
        /// What `rubato` said.
        why: String,
    },
    /// The conversion ran and failed.
    #[error("converting {from} Hz to {to} Hz failed: {why}")]
    Failed {
        /// What went in.
        from: u32,
        /// What was asked for.
        to: u32,
        /// What `rubato` said.
        why: String,
    },
}

/// Convert audio to a different sample rate.
///
/// Audio that is already at `wanted` is returned untouched, which is the common
/// case and costs nothing — a 16 kHz WAV going into the recogniser should not
/// be run through an interpolator to be handed back.
///
/// # Errors
///
/// [`ResampleFault`] naming both rates. Never a silent pass-through: audio at
/// the wrong rate reaching a model is the failure this module exists to make
/// impossible, so failing to convert has to be louder than not converting.
pub fn to(audio: &Pcm, wanted: SampleRate) -> Result<Pcm, ResampleFault> {
    let from = audio.rate();
    if from == wanted {
        return Ok(audio.clone());
    }
    if audio.is_empty() {
        // Nothing to convert. Not an error, and not something to hand a
        // resampler either -- it would report a construction failure about a
        // clip that simply is not there.
        return Ok(Pcm::empty(wanted));
    }

    let ratio = f64::from(wanted.into_inner()) / f64::from(from.into_inner());
    let mut resampler =
        Async::<f32>::new_sinc(ratio, 1.0, &quality(), CHUNK, 1, FixedAsync::Input)
            .map_err(|why| ResampleFault::Impossible {
                from: from.into_inner(),
                to: wanted.into_inner(),
                why: why.to_string(),
            })?;

    let frames = audio.samples().len();
    let input =
        audioadapter_buffers::direct::InterleavedSlice::new(audio.samples(), 1, frames)
            .map_err(|why| ResampleFault::Failed {
                from: from.into_inner(),
                to: wanted.into_inner(),
                why: why.to_string(),
            })?;

    let output = resampler.process_all(&input, frames, None).map_err(|why| {
        ResampleFault::Failed {
            from: from.into_inner(),
            to: wanted.into_inner(),
            why: why.to_string(),
        }
    })?;

    let converted = Pcm::new(output.take_data(), wanted);
    tracing::debug!(
        from = from.into_inner(),
        to = wanted.into_inner(),
        was = frames,
        now = converted.samples().len(),
        "resampled"
    );
    Ok(converted)
}

/// A resampler that keeps its state between blocks.
///
/// # Why [`to`] is not enough
///
/// [`to`] builds a resampler, converts a whole clip, and throws it away. For a
/// file that is right. For a *stream* it is wrong twice over, and the second
/// way is the one that hurts:
///
/// - **It is slow.** A 256-tap sinc resampler with 256× oversampling computes a
///   sixty-five-thousand-entry table when it is constructed. Doing that on
///   every 16 ms block of captured audio is enough work to stall the capture
///   thread — which it did, and the microphone reported "a buffer underrun or
///   overrun occurred", which is a message about the symptom.
/// - **It is discontinuous.** The filter's memory of the samples before this
///   block is what makes the block boundary inaudible. Discarded, every
///   boundary is a small click, sixty times a second.
///
/// So a stream builds one resampler and feeds it. Audio it cannot yet convert —
/// the resampler works in fixed chunks — is held until there is enough.
#[derive(Debug)]
#[non_exhaustive]
pub struct Stream {
    from: SampleRate,
    to: SampleRate,
    /// `None` when the rates match and there is nothing to do.
    resampler: Option<Async<f32>>,
    /// Input that has arrived and does not yet fill a chunk.
    waiting: Vec<f32>,
}

impl Stream {
    /// A resampler for this pair of rates, built once.
    ///
    /// # Errors
    ///
    /// [`ResampleFault::Impossible`] when the ratio is one `rubato` will not
    /// take.
    pub fn new(from: SampleRate, to: SampleRate) -> Result<Self, ResampleFault> {
        if from == to {
            return Ok(Self {
                from,
                to,
                resampler: None,
                waiting: Vec::new(),
            });
        }
        let ratio = f64::from(to.into_inner()) / f64::from(from.into_inner());
        let resampler =
            Async::<f32>::new_sinc(ratio, 1.0, &quality(), CHUNK, 1, FixedAsync::Input)
                .map_err(|why| ResampleFault::Impossible {
                    from: from.into_inner(),
                    to: to.into_inner(),
                    why: why.to_string(),
                })?;
        Ok(Self {
            from,
            to,
            resampler: Some(resampler),
            waiting: Vec::with_capacity(CHUNK * 2),
        })
    }

    /// What goes in.
    #[must_use]
    pub const fn from(&self) -> SampleRate {
        self.from
    }

    /// What comes out.
    #[must_use]
    pub const fn to(&self) -> SampleRate {
        self.to
    }

    /// Convert what has arrived, holding back anything that does not yet fill a
    /// chunk.
    ///
    /// The output is whatever was ready. An empty result is the ordinary case
    /// when less than a chunk has arrived, and not a problem.
    ///
    /// # Errors
    ///
    /// [`ResampleFault::Failed`] when the conversion itself fails.
    pub fn feed(&mut self, arrived: &[f32]) -> Result<Vec<f32>, ResampleFault> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(arrived.to_vec());
        };
        self.waiting.extend_from_slice(arrived);

        let failed = |why: rubato::ResampleError| ResampleFault::Failed {
            from: self.from.into_inner(),
            to: self.to.into_inner(),
            why: why.to_string(),
        };

        let mut converted = Vec::new();
        loop {
            let wanted = resampler.input_frames_next();
            if self.waiting.len() < wanted {
                break;
            }
            let chunk: Vec<f32> = self.waiting.drain(..wanted).collect();
            let input =
                audioadapter_buffers::direct::InterleavedSlice::new(&chunk, 1, wanted)
                    .map_err(|why| ResampleFault::Failed {
                        from: self.from.into_inner(),
                        to: self.to.into_inner(),
                        why: why.to_string(),
                    })?;
            let out = resampler.process(&input, None).map_err(failed)?;
            converted.extend_from_slice(&out.take_data());
        }
        Ok(converted)
    }
}

/// The filter settings both the one-shot and the streaming resampler use.
///
/// 256 taps and a Blackman-Harris window: what `rubato`'s own documentation
/// gives for "high quality". Speech at these ratios is nowhere near demanding
/// enough to need more.
const fn quality() -> SincInterpolationParameters {
    SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: Some(0.95),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(hz: u32) -> SampleRate {
        SampleRate::try_new(hz).expect("a legal rate")
    }

    /// One second of a tone at `hz`, without a cast in sight: the step is
    /// accumulated rather than divided out of a sample index.
    fn tone(hz: f32, at: SampleRate) -> Pcm {
        let frames = at.into_inner();
        let step = 1.0_f32 / f64_to_f32(f64::from(frames));
        let mut when = 0.0_f32;
        let samples: Vec<f32> = (0..frames)
            .map(|_ignored| {
                let value = (when * hz * std::f32::consts::TAU).sin() * 0.5;
                when += step;
                value
            })
            .collect();
        Pcm::new(samples, at)
    }

    /// The one narrowing in the tests, in one place, for the same reason
    /// [`crate::samples`] has three.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "a sample rate is at most 192000, which f32 holds exactly"
    )]
    fn f64_to_f32(value: f64) -> f32 {
        value as f32
    }

    /// A one-second tone stays a one-second tone. Getting this wrong is the
    /// 0.7 bug that sounded like a voice at half speed.
    #[test]
    fn a_second_of_audio_is_still_a_second() {
        let source = rate(48_000);
        let converted = to(&tone(440.0, source), SampleRate::recognition())
            .expect("48 kHz to 16 kHz is an ordinary ratio");

        assert_eq!(converted.rate(), SampleRate::recognition());
        let seconds = converted.duration().as_secs_f32();
        assert!(
            (seconds - 1.0).abs() < 0.02,
            "a second became {seconds} seconds"
        );
        assert!(converted.is_finite(), "resampling produced a NaN");
        assert!(converted.peak() > 0.2, "the tone was lost entirely");
    }

    /// Upwards as well as downwards: a Piper voice at 22.05 kHz has to reach a
    /// device running at 48.
    #[test]
    fn it_converts_upwards_too() {
        let converted =
            to(&tone(220.0, rate(22_050)), rate(48_000)).expect("an ordinary ratio");
        let seconds = converted.duration().as_secs_f32();
        assert!((seconds - 1.0).abs() < 0.02, "a second became {seconds}");
    }

    /// Audio already at the wanted rate comes back untouched, sample for
    /// sample. Running it through an interpolator would be both slower and
    /// slightly worse.
    #[test]
    fn audio_already_at_the_rate_is_not_touched() {
        let original = Pcm::new(vec![0.1, -0.2, 0.3], SampleRate::recognition());
        let same = to(&original, SampleRate::recognition()).expect("nothing to do");
        assert_eq!(same.samples(), original.samples());
    }

    /// A stream fed in small blocks produces the same length as the one-shot
    /// conversion of the whole thing. If it did not, the difference would be
    /// audio lost at every block boundary — sixty times a second.
    #[test]
    fn a_stream_in_small_blocks_matches_a_whole_clip() {
        let source = rate(48_000);
        let whole = tone(440.0, source);
        let at_once = to(&whole, SampleRate::recognition()).expect("an ordinary ratio");

        let mut stream =
            Stream::new(source, SampleRate::recognition()).expect("an ordinary ratio");
        let mut piecemeal = Vec::new();
        // 768 samples is what a 16 ms capture block looks like at 48 kHz.
        for block in whole.samples().chunks(768) {
            piecemeal.extend_from_slice(&stream.feed(block).expect("nothing to fail"));
        }

        let difference = at_once.samples().len().abs_diff(piecemeal.len());
        assert!(
            difference < CHUNK,
            "a whole clip gave {} samples and blocks gave {}",
            at_once.samples().len(),
            piecemeal.len()
        );
        assert!(
            piecemeal.iter().copied().all(f32::is_finite),
            "streaming produced a NaN"
        );
        let peak = piecemeal
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        assert!(peak > 0.2, "the tone was lost: peak {peak}");
    }

    /// Matching rates are a pass-through with no resampler built at all — the
    /// case that matters because it is the common one.
    #[test]
    fn a_stream_at_the_same_rate_hands_samples_straight_back() {
        let mut stream = Stream::new(SampleRate::recognition(), SampleRate::recognition())
            .expect("nothing to do");
        let out = stream.feed(&[0.1, -0.2, 0.3]).expect("nothing to fail");
        assert_eq!(out, vec![0.1, -0.2, 0.3]);
    }

    #[test]
    fn nothing_converts_to_nothing() {
        let empty = to(&Pcm::empty(rate(48_000)), SampleRate::recognition())
            .expect("an empty clip is not a failure");
        assert!(empty.is_empty());
        assert_eq!(empty.rate(), SampleRate::recognition());
    }
}
