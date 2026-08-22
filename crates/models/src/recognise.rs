//! Whisper, through `CTranslate2`.
//!
//! # The empty string meant four things
//!
//! 0.7's `stt.transcribe()` returned `""` for audio that was too short, for
//! audio the model found no words in, and for audio it filtered as noise. The
//! caller dropped the utterance with no state change and no message, so the
//! three were indistinguishable from the outside — and from the user's side the
//! app simply did nothing, three different ways.
//!
//! [`Transcript`] is that empty string with its reason attached.
//!
//! # A file `CTranslate2` wants and the models do not carry
//!
//! `ct2rs::Whisper::new` reads `preprocessor_config.json` from the model
//! directory, and the Systran faster-whisper models do not ship one —
//! faster-whisper computes the mel spectrogram itself and never needed it.
//! Found in M0. [`Recogniser::load`] writes it when it is absent, and says so
//! when the directory is read-only rather than failing with a message about a
//! file the user has never heard of.

use std::path::Path;
use std::time::Duration;

use ct2rs::ComputeType as Ct2ComputeType;

use crate::runtime::Device;
use voice2tts_core::language::Heard;
use voice2tts_core::modes::{ComputeType, WhisperTask};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::{BeamSize, Threads};

use crate::whisper::Driver;

/// Anything shorter than this cannot hold a word.
///
/// 0.7 used the same threshold and returned `""`, which the caller could not
/// tell from silence. The number is not the improvement; saying which one it
/// was is.
const TOO_SHORT: Duration = Duration::from_millis(100);

/// What came back from the recogniser.
///
/// Three outcomes, not one string that is sometimes empty. The caller can act
/// differently on each, and — more to the point — can *say* which one happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transcript {
    /// Words were recognised.
    Words(String),
    /// The audio was too short to contain any.
    ///
    /// A key tapped rather than held, almost always. Worth a different message
    /// from silence, because the fix is different.
    TooShort(Duration),
    /// The model ran on real audio and found no words in it.
    ///
    /// A muted microphone, a wrong input device, or nobody talking.
    Silence,
}

impl Transcript {
    /// The words, if there were any.
    #[must_use]
    pub fn words(&self) -> Option<&str> {
        match self {
            Self::Words(text) => Some(text),
            Self::TooShort(_) | Self::Silence => None,
        }
    }

    /// A sentence for the interface, saying which of the three this is.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Words(text) => text.clone(),
            Self::TooShort(held) => format!(
                "Nothing to recognise — the recording was {} ms long.",
                held.as_millis()
            ),
            Self::Silence => {
                "Nothing was said, or the microphone is not hearing you.".to_owned()
            }
        }
    }
}

/// Why recognition could not happen at all.
#[derive(Debug, thiserror::Error)]
pub enum RecogniseFault {
    /// The model directory is not one.
    #[error("{path} is not a converted Whisper model: {why}")]
    WillNotLoad {
        /// Which directory.
        path: String,
        /// What `CTranslate2` said.
        why: String,
    },
    /// The model directory is missing the file `CTranslate2` reads and cannot
    /// be written to.
    #[error(
        "{path} has no preprocessor_config.json and one cannot be written there ({why}). \
         Re-download the model, or move it somewhere writable."
    )]
    CannotPrepare {
        /// Which directory.
        path: String,
        /// What the filesystem said.
        why: String,
    },
    /// The audio is not at the rate the model needs.
    ///
    /// A fault rather than a silent resample: resampling here would hide the
    /// fact that some earlier stage lost track of the rate, and that is the bug
    /// 0.7 shipped as a voice speaking at half speed.
    #[error("recognition needs {wanted} Hz and was given {given} Hz")]
    WrongRate {
        /// What the model needs.
        wanted: u32,
        /// What it was handed.
        given: u32,
    },
    /// The model ran and failed.
    #[error("recognition failed: {0}")]
    Failed(String),
    /// An English-only model was asked to translate.
    ///
    /// Not a shrug. The `.en` models have no task token in their vocabulary at
    /// all, so transcribing instead would report a translation that did not
    /// happen — which is the shape of failure this rewrite exists to remove.
    #[error(
        "{model} only understands English, so it cannot translate. \n         Choose a multilingual model, or translate with the downloaded models."
    )]
    CannotTranslate {
        /// Which model.
        model: String,
    },
}

/// A loaded Whisper model.
///
/// Holding one means the weights parsed and the tokenizer loaded — not that a
/// directory exists, which is what 0.7 checked.
///
/// A thin layer over [`crate::whisper::Driver`], which is where the prompt is
/// built. The split is deliberate: this decides *whether* there were words,
/// and the driver decides *what* to ask the model.
#[derive(Debug)]
#[non_exhaustive]
pub struct Recogniser {
    driver: Driver,
}

impl Recogniser {
    /// Load a converted Whisper model.
    ///
    /// # Errors
    ///
    /// [`RecogniseFault::WillNotLoad`] when `CTranslate2` refuses the
    /// directory.
    pub fn load(
        directory: &Path,
        device: Device,
        compute: ComputeType,
        threads: Threads,
    ) -> Result<Self, RecogniseFault> {
        Ok(Self {
            driver: Driver::load(directory, device, compute, threads)?,
        })
    }

    /// The directory name, which is what [`voice2tts_core::plan::Recogniser`]
    /// reads to work out what this model can be asked to do.
    #[must_use]
    pub fn name(&self) -> &str {
        self.driver.name()
    }

    /// Whether this model can hear anything but English.
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.driver.is_multilingual()
    }

    /// The rate this model needs, which is 16 kHz for every Whisper there is.
    #[must_use]
    pub fn rate(&self) -> SampleRate {
        SampleRate::recognition()
    }

    /// Recognise one utterance.
    ///
    /// # Errors
    ///
    /// [`RecogniseFault::WrongRate`] when the audio is not at the model's rate,
    /// or [`RecogniseFault::Failed`] when the model itself fails. Audio that is
    /// too short or contains no words is **not** an error — it is a
    /// [`Transcript`] variant, because it is an outcome rather than a failure.
    pub fn hear(
        &self,
        audio: &Pcm,
        language: Heard,
        task: WhisperTask,
        beam: BeamSize,
    ) -> Result<Transcript, RecogniseFault> {
        self.hear_with(None, audio, language, task, beam)
    }

    /// Recognise audio that follows text already recognised.
    ///
    /// `context` is what was said just before — committed, handed-on words —
    /// and it reaches the decoder as the previous text, which is how spelling
    /// and names stay consistent from one streaming stretch to the next (see
    /// [`crate::whisper`]). Sentence mode uses [`Recogniser::hear`]: every
    /// utterance there is its own cold start, deliberately, because a prompt
    /// that carries a mishearing forward is the known way Whisper gets stuck
    /// repeating one.
    ///
    /// # Errors
    ///
    /// As [`Recogniser::hear`].
    pub fn hear_after(
        &self,
        context: &str,
        audio: &Pcm,
        language: Heard,
        task: WhisperTask,
        beam: BeamSize,
    ) -> Result<Transcript, RecogniseFault> {
        self.hear_with(Some(context), audio, language, task, beam)
    }

    fn hear_with(
        &self,
        context: Option<&str>,
        audio: &Pcm,
        language: Heard,
        task: WhisperTask,
        beam: BeamSize,
    ) -> Result<Transcript, RecogniseFault> {
        let wanted = self.rate();
        if audio.rate() != wanted {
            return Err(RecogniseFault::WrongRate {
                wanted: wanted.into_inner(),
                given: audio.rate().into_inner(),
            });
        }

        let held = audio.duration();
        if held < TOO_SHORT {
            tracing::debug!(millis = held.as_millis(), "too short to hold a word");
            return Ok(Transcript::TooShort(held));
        }

        // Asking an English-only model to translate is a request it cannot
        // honour: it has no task token at all. Refused here rather than
        // silently transcribing, which would report a translation that did not
        // happen -- the exact failure this rewrite exists to remove.
        if matches!(task, WhisperTask::Translate) && !self.driver.is_multilingual() {
            return Err(RecogniseFault::CannotTranslate {
                model: self.driver.name().to_owned(),
            });
        }

        let text = self
            .driver
            .run(audio.samples(), language, task, beam, context)?;
        if text.is_empty() {
            tracing::debug!(seconds = held.as_secs_f32(), "real audio, no words");
            return Ok(Transcript::Silence);
        }
        // A decoder that never found end-of-text repeats its last word until
        // the length cap. The cap is proportional to the audio now, and what
        // still gets through is cut to one copy here -- said in the log, not
        // silently, because it is the model misbehaving and worth knowing
        // about. See `voice2tts_core::runaway`.
        let trimmed = voice2tts_core::runaway::cut(&text);
        if trimmed.removed() > 0 {
            tracing::warn!(
                removed = trimmed.removed(),
                kept = trimmed.text(),
                seconds = held.as_secs_f32(),
                "the recogniser ran away repeating itself; the repetition was cut"
            );
        }
        Ok(Transcript::Words(trimmed.into_text()))
    }
}

/// Our quantisation choice, in `CTranslate2`'s spelling.
///
/// # `Auto` is a choice, not a shrug
///
/// `CTranslate2`'s `DEFAULT` means "whatever the model was saved as", and the
/// Systran Whisper conversions are saved as float16. On a processor that is
/// silently converted to **float32** — and it says so in a log line nobody
/// reads:
///
/// ```text
/// the compute type inferred from the saved model is float16, but the target
/// device or backend do not support efficient float16 computation
/// ```
///
/// So `Auto` says what it has always claimed to mean: **int8 on a processor,
/// float16 on a GPU.** The device has to be known to answer that, which is why
/// this takes one.
///
/// # What int8 is actually worth
///
/// Less than the folklore says, and it is worth writing down rather than
/// repeating. Measured in M5 on this machine — `base.en`, oneDNN, sixteen
/// threads, one pass over a thirty-second buffer — int8 came in around 900 ms
/// and float32 around 950 ms. Under a tenth, well inside the run-to-run
/// variation.
///
/// The reason to prefer int8 is therefore **memory**, not speed: half the
/// weights resident, which is what decides whether `small` fits alongside a
/// browser on an eight-gigabyte laptop. On a machine without oneDNN's kernels
/// the gap is real, which is the other reason not to make float32 the default
/// on the strength of one processor's numbers.
pub(crate) const fn to_ct2(compute: ComputeType, device: Device) -> Ct2ComputeType {
    match compute {
        ComputeType::Auto => match device {
            // The card's tensor units run half precision natively; int8 on
            // the GPU buys memory and costs a conversion per layer.
            Device::Cuda => Ct2ComputeType::FLOAT16,
            Device::Cpu => Ct2ComputeType::INT8,
        },
        ComputeType::Int8 => Ct2ComputeType::INT8,
        ComputeType::Int8Float16 => Ct2ComputeType::INT8_FLOAT16,
        ComputeType::Float16 => Ct2ComputeType::FLOAT16,
        ComputeType::Float32 => Ct2ComputeType::FLOAT32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 0.7 bug as a test. Three outcomes that were one empty string, and
    /// each one says something different to the person looking at the window.
    #[test]
    fn an_empty_result_says_which_kind_of_empty_it_was() {
        let short = Transcript::TooShort(Duration::from_millis(40));
        let silent = Transcript::Silence;

        assert_eq!(short.words(), None);
        assert_eq!(silent.words(), None);
        assert_ne!(
            short.describe(),
            silent.describe(),
            "these were the same empty string in 0.7"
        );
        assert!(short.describe().contains("40"), "{}", short.describe());
        assert!(
            silent.describe().contains("microphone"),
            "{}",
            silent.describe()
        );
    }

    #[test]
    fn words_are_words() {
        let heard = Transcript::Words("hello there".to_owned());
        assert_eq!(heard.words(), Some("hello there"));
        assert_eq!(heard.describe(), "hello there");
    }

    /// Resampling silently would hide a stage that lost track of the rate,
    /// which in 0.7 was a voice speaking at half speed with nothing reported.
    #[test]
    fn the_wrong_rate_names_both_numbers() {
        let fault = RecogniseFault::WrongRate {
            wanted: 16_000,
            given: 48_000,
        };
        let said = fault.to_string();
        assert!(said.contains("16000") && said.contains("48000"), "{said}");
    }

    /// An English-only model has no translate token in its vocabulary at all.
    /// Asking anyway and transcribing instead would report a translation that
    /// did not happen, which is the shape of failure this rewrite removes.
    #[test]
    fn an_english_only_model_refuses_to_translate_rather_than_pretending() {
        let fault = RecogniseFault::CannotTranslate {
            model: "base.en".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("base.en"), "{said}");
        assert!(said.contains("multilingual"), "{said}");
    }
}
