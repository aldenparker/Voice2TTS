//! Piper synthesis, owned rather than borrowed.
//!
//! M0 found that `piper-rs` deserialises its phoneme table with `char` keys and
//! therefore **cannot load any of the voices we ship** — `aɪ`, `aʊ`, `ɔɪ`, `eɪ`
//! and `oʊ` are in every one of these files. That was the finding that said to
//! expect to own this layer, and this is that.
//!
//! Owning it buys three things beyond loading at all:
//!
//! - **Longest-match phoneme lookup.** Per-character lookup loads the voice and
//!   then mispronounces every diphthong, which is worse than failing.
//! - **Empty output is a fault.** 0.7's Piper caught its own errors and returned
//!   0.0 s of audio while the app reported that it was speaking.
//! - **No `unwrap`.** `piper-rs` has eight, on tensor construction paths a
//!   malformed voice config reaches.

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use voice2tts_core::pcm::Pcm;

use crate::phonemes::{self, PhonemeFault};
use crate::runtime::Onnx;
use crate::voices::{Inference, Installed, VoiceConfig};

/// Why a voice will not speak.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SynthFault {
    /// The weights would not load.
    #[error("{key} will not load: {why}")]
    WillNotLoad {
        /// Which voice.
        key: String,
        /// What ONNX Runtime said.
        why: String,
    },
    /// The text could not be turned into phonemes.
    #[error(transparent)]
    Phonemes(#[from] PhonemeFault),
    /// Every symbol was dropped, so the model would be handed an empty
    /// sequence.
    ///
    /// This is a real state, not a hypothetical: it is what happens when text
    /// in one language is sent to a voice trained in another whose table shares
    /// none of its symbols. In 0.7 it produced silence.
    #[error(
        "{key} knows none of the {dropped} symbols in {text:?}, so it would say nothing"
    )]
    NothingToSay {
        /// Which voice.
        key: String,
        /// What was asked for.
        text: String,
        /// How many symbols it did not recognise.
        dropped: usize,
    },
    /// The model ran and failed.
    #[error("{key} failed while speaking: {why}")]
    Inference {
        /// Which voice.
        key: String,
        /// What ONNX Runtime said.
        why: String,
    },
    /// The model ran and produced nothing usable.
    ///
    /// The exact 0.7 failure, promoted from silence to an error: an empty
    /// buffer, or one containing a NaN, both reach the sound card as nothing at
    /// all with no fault reported anywhere.
    #[error("{key} produced {why}, which the far end would hear as silence")]
    NoAudio {
        /// Which voice.
        key: String,
        /// Empty, or not finite.
        why: &'static str,
    },
}

/// A loaded voice.
///
/// Holding one is proof that the weights parsed and a session was built — the
/// "proved, not present" rule in a type. It is `!Sync` by way of `Session`, and
/// deliberately so: it belongs to one stage thread, which is the whole shape of
/// the engine.
#[derive(Debug)]
#[non_exhaustive]
pub struct Synthesiser {
    key: String,
    config: VoiceConfig,
    session: Session,
}

impl Synthesiser {
    /// Load a voice.
    ///
    /// Takes [`Onnx`] rather than assuming the runtime is up, so "forgot to
    /// load ONNX Runtime" is a compile error instead of a hang.
    ///
    /// # Errors
    ///
    /// [`SynthFault::WillNotLoad`] naming the voice and what ONNX Runtime said.
    pub fn load(voice: &Installed, _runtime: Onnx) -> Result<Self, SynthFault> {
        let session = build_session(voice.model(), voice.key())?;
        tracing::info!(voice = voice.key(), "voice loaded");
        Ok(Self {
            key: voice.key().to_owned(),
            config: voice.config().clone(),
            session,
        })
    }

    /// The voice key, for a log line or a report.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// What the voice's config says.
    #[must_use]
    pub const fn config(&self) -> &VoiceConfig {
        &self.config
    }

    /// Speak some text, at this voice's own sample rate.
    ///
    /// Empty text produces empty audio and no error — the caller asked for
    /// nothing. Text that *becomes* nothing is a fault, because that is the
    /// case somebody has to be told about.
    ///
    /// # Errors
    ///
    /// [`SynthFault`] naming the voice and which of the four ways it failed.
    pub fn speak(&mut self, text: &str) -> Result<Pcm, SynthFault> {
        self.speak_with(text, self.config.inference(), 0)
    }

    /// Speak with the inference settings and speaker overridden.
    ///
    /// # Errors
    ///
    /// As [`Synthesiser::speak`].
    pub fn speak_with(
        &mut self,
        text: &str,
        shape: Inference,
        speaker: i64,
    ) -> Result<Pcm, SynthFault> {
        let phonemes = phonemes::phonemise(text, self.config.phonemiser())?;
        if phonemes.is_empty() {
            return Ok(Pcm::empty(self.config.rate()));
        }

        let (ids, dropped) = self.config.to_ids(&phonemes);
        // Two markers and nothing between them: every symbol was dropped.
        if ids.len() <= 2 {
            return Err(SynthFault::NothingToSay {
                key: self.key.clone(),
                text: text.to_owned(),
                dropped,
            });
        }
        if dropped > 0 {
            tracing::warn!(
                voice = %self.key,
                dropped,
                "the voice does not know some of these symbols; they were skipped"
            );
        }

        let samples = self.infer(&ids, shape, speaker)?;

        let pcm = Pcm::new(samples, self.config.rate());
        if pcm.is_empty() {
            return Err(SynthFault::NoAudio {
                key: self.key.clone(),
                why: "no audio at all",
            });
        }
        if !pcm.is_finite() {
            return Err(SynthFault::NoAudio {
                key: self.key.clone(),
                why: "samples that are not numbers",
            });
        }
        tracing::debug!(voice = %self.key, seconds = pcm.duration().as_secs_f32(), "spoke");
        Ok(pcm)
    }

    /// Run the model. Split out so [`Synthesiser::speak_with`] reads as the
    /// sequence of checks it is.
    fn infer(
        &mut self,
        ids: &[i64],
        shape: Inference,
        speaker: i64,
    ) -> Result<Vec<f32>, SynthFault> {
        let failed = |why: ort::Error| SynthFault::Inference {
            key: self.key.clone(),
            why: why.to_string(),
        };

        let length = i64::try_from(ids.len()).unwrap_or(i64::MAX);
        let tokens =
            Tensor::from_array(([1_usize, ids.len()], ids.to_vec())).map_err(failed)?;
        let lengths = Tensor::from_array(([1_usize], vec![length])).map_err(failed)?;
        let scales = Tensor::from_array((
            [3_usize],
            vec![shape.noise_scale, shape.length_scale, shape.noise_w],
        ))
        .map_err(failed)?;

        let outputs = if self.config.speakers() > 1 {
            let who = Tensor::from_array(([1_usize], vec![speaker])).map_err(failed)?;
            self.session.run(ort::inputs![tokens, lengths, scales, who])
        } else {
            self.session.run(ort::inputs![tokens, lengths, scales])
        }
        .map_err(failed)?;

        let Some(first) = outputs.iter().next() else {
            return Err(SynthFault::NoAudio {
                key: self.key.clone(),
                why: "no output tensor at all",
            });
        };
        let (_shape, audio) = first.1.try_extract_tensor::<f32>().map_err(failed)?;
        Ok(audio.to_vec())
    }
}

/// Prove a voice can be loaded, without keeping it.
///
/// This is what turns "the file is there" into "it works", which is the
/// distinction 0.7 could not make anywhere. Used to fill in
/// [`voice2tts_core::plan::Speakable`] before the plan is built.
#[must_use]
pub fn prove(voice: &Installed, runtime: Onnx) -> voice2tts_core::plan::Speakable {
    use voice2tts_core::plan::Speakable;
    match Synthesiser::load(voice, runtime) {
        Ok(_loaded) => Speakable::Yes,
        Err(why) => Speakable::No(why.to_string()),
    }
}

/// Build the ONNX session, with the error carrying the voice key.
fn build_session(model: &Path, key: &str) -> Result<Session, SynthFault> {
    let refused = |why: ort::Error| SynthFault::WillNotLoad {
        key: key.to_owned(),
        why: why.to_string(),
    };
    Session::builder()
        .map_err(refused)?
        .commit_from_file(model)
        .map_err(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every message has to name the voice. "Failed to process utterance" with
    /// no voice in it is the 0.7 report that took three exchanges to diagnose.
    #[test]
    fn every_fault_names_the_voice() {
        let faults = [
            SynthFault::WillNotLoad {
                key: "en_amy".to_owned(),
                why: "no such file".to_owned(),
            },
            SynthFault::NothingToSay {
                key: "en_amy".to_owned(),
                text: "こんにちは".to_owned(),
                dropped: 5,
            },
            SynthFault::Inference {
                key: "en_amy".to_owned(),
                why: "shape mismatch".to_owned(),
            },
            SynthFault::NoAudio {
                key: "en_amy".to_owned(),
                why: "no audio at all",
            },
        ];
        for fault in faults {
            let said = fault.to_string();
            assert!(said.contains("en_amy"), "{said}");
        }
    }

    /// Silence is the failure this app must never ship. An empty buffer is an
    /// error with a name, not a short utterance.
    #[test]
    fn producing_no_audio_reads_as_the_problem_it_is() {
        let fault = SynthFault::NoAudio {
            key: "en_amy".to_owned(),
            why: "no audio at all",
        };
        assert!(fault.to_string().contains("silence"), "{fault}");
    }
}
