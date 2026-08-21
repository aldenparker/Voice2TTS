//! WAV files in and out.
//!
//! The one audio format the app reads and writes directly: test fixtures, the
//! `--out` of a synthesis run, and the recording a bug report carries. Not a
//! general media layer — anything else is somebody's transcoding problem, not
//! ours.
//!
//! # Everything becomes mono `f32`
//!
//! Every model in this app takes one channel of `f32` samples in `[-1, 1]`, so
//! that is what comes out of here regardless of what went in. A stereo file is
//! averaged rather than having one channel picked: picking is what 0.7's
//! capture did, and on a machine whose microphone was wired to the right
//! channel it produced perfect, confident silence.

use std::path::Path;

use voice2tts_core::pcm::{Pcm, SampleRate};

use crate::samples;

/// Why a WAV file could not be read or written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WavFault {
    /// The file could not be opened, or is not a WAV.
    #[error("{path} cannot be read as a WAV file: {why}")]
    Unreadable {
        /// Which file.
        path: String,
        /// What `hound` said.
        why: String,
    },
    /// The file could not be written.
    #[error("{path} cannot be written: {why}")]
    Unwritable {
        /// Which file.
        path: String,
        /// What `hound` said.
        why: String,
    },
    /// The header claims a rate no device or model works at.
    #[error("{path} claims a sample rate of {rate} Hz, which is not one")]
    ImpossibleRate {
        /// Which file.
        path: String,
        /// What the header said.
        rate: u32,
    },
    /// The header claims no channels at all.
    #[error("{path} claims {channels} channels, so there is nothing in it")]
    NoChannels {
        /// Which file.
        path: String,
        /// What the header said.
        channels: u16,
    },
}

/// Read a WAV file as mono `f32`.
///
/// Integer formats are scaled by the full range of their bit depth, so a
/// full-scale 16-bit sample arrives as 1.0 and not 32767.0 — which is the
/// mistake that makes a recogniser hear white noise.
///
/// # Errors
///
/// [`WavFault`] naming the file and what is wrong with it.
pub fn read(path: &Path) -> Result<Pcm, WavFault> {
    let reader = hound::WavReader::open(path).map_err(|why| WavFault::Unreadable {
        path: path.display().to_string(),
        why: why.to_string(),
    })?;
    let spec = reader.spec();

    let rate = SampleRate::try_new(spec.sample_rate).map_err(|_ignored| {
        WavFault::ImpossibleRate {
            path: path.display().to_string(),
            rate: spec.sample_rate,
        }
    })?;
    let channels = usize::from(spec.channels);
    if channels == 0 {
        return Err(WavFault::NoChannels {
            path: path.display().to_string(),
            channels: spec.channels,
        });
    }

    let interleaved = read_samples(reader, path)?;
    let mono = if channels == 1 {
        interleaved
    } else {
        // Average rather than pick. Picking a channel is what 0.7's capture
        // did, and a microphone wired to the other one produced silence that
        // nothing anywhere reported.
        interleaved.chunks(channels).map(samples::mean).collect()
    };

    Ok(Pcm::new(mono, rate))
}

/// Pull every sample out, whatever the file's format, as `f32` in `[-1, 1]`.
fn read_samples(
    reader: hound::WavReader<std::io::BufReader<std::fs::File>>,
    path: &Path,
) -> Result<Vec<f32>, WavFault> {
    let spec = reader.spec();
    let failed = |why: hound::Error| WavFault::Unreadable {
        path: path.display().to_string(),
        why: why.to_string(),
    };

    let mut reader = reader;
    match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<f32>, _>>()
            .map_err(failed),
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| samples::from_int(value, bits)))
                .collect::<Result<Vec<f32>, _>>()
                .map_err(failed)
        }
    }
}

/// Write mono audio as a 16-bit WAV.
///
/// Sixteen bits because everything that opens a WAV reads it and the extra
/// depth buys nothing here — this is speech that came out of a vocoder or went
/// into a microphone, not a master.
///
/// # Errors
///
/// [`WavFault::Unwritable`] naming the file and what the filesystem said.
pub fn write(path: &Path, audio: &Pcm) -> Result<(), WavFault> {
    let failed = |why: hound::Error| WavFault::Unwritable {
        path: path.display().to_string(),
        why: why.to_string(),
    };

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio.rate().into_inner(),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(failed)?;
    for sample in audio.samples() {
        writer
            .write_sample(samples::to_i16(*sample))
            .map_err(failed)?;
    }
    writer.finalize().map_err(failed)?;
    tracing::debug!(file = %path.display(), seconds = audio.duration().as_secs_f32(), "wrote a WAV");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("voice2tts-tests").join("wav");
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        dir.join(name)
    }

    fn rate(hz: u32) -> SampleRate {
        SampleRate::try_new(hz).expect("a legal rate")
    }

    #[test]
    fn what_is_written_is_what_comes_back() {
        let path = scratch("round-trip.wav");
        let original = Pcm::new(vec![0.0, 0.5, -0.5, 0.25], rate(16_000));
        write(&path, &original).expect("a writable temporary directory");

        let back = read(&path).expect("the file we just wrote");
        assert_eq!(back.rate(), original.rate());
        assert_eq!(back.samples().len(), original.samples().len());
        for (was, is) in original.samples().iter().zip(back.samples()) {
            assert!(
                (was - is).abs() < 0.001,
                "16-bit round trip lost too much: {was} -> {is}"
            );
        }
    }

    /// Full scale has to arrive as 1.0, not 32767.0. Getting this wrong hands
    /// the recogniser numbers in the thousands, which sounds like white noise
    /// and transcribes like it too.
    #[test]
    fn integer_samples_arrive_between_minus_one_and_one() {
        let path = scratch("full-scale.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).expect("writable");
        for sample in [i16::MAX, 0, i16::MIN + 1] {
            writer.write_sample(sample).expect("writable");
        }
        writer.finalize().expect("writable");

        let back = read(&path).expect("the file we just wrote");
        assert!(
            (back.samples()[0] - 1.0).abs() < 0.001,
            "{:?}",
            back.samples()
        );
        assert!(back.samples()[1].abs() < 0.001);
        assert!(
            (back.samples()[2] + 1.0).abs() < 0.001,
            "{:?}",
            back.samples()
        );
    }

    /// A microphone wired to the right channel of a stereo interface produced
    /// perfect silence in 0.7, because capture picked channel zero.
    #[test]
    fn a_stereo_file_is_averaged_not_picked() {
        let path = scratch("stereo.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&path, spec).expect("writable");
        // Left silent, right loud. Picking the left gives nothing at all.
        for _frame in 0..4_u8 {
            writer.write_sample(0_i16).expect("writable");
            writer.write_sample(i16::MAX).expect("writable");
        }
        writer.finalize().expect("writable");

        let back = read(&path).expect("the file we just wrote");
        assert_eq!(back.samples().len(), 4_usize, "one sample per frame");
        assert!(
            back.peak() > 0.4,
            "the signal was on the other channel and was lost: {:?}",
            back.samples()
        );
    }

    #[test]
    fn a_file_that_is_not_there_says_so() {
        let refused = read(&scratch("never-written.wav"));
        assert!(
            matches!(refused, Err(WavFault::Unreadable { .. })),
            "{refused:?}"
        );
    }
}
