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

use std::fs;
use std::path::Path;
use std::time::Duration;

use ct2rs::{ComputeType as Ct2ComputeType, Config, Device, Whisper, WhisperOptions};
use voice2tts_core::language::Heard;
use voice2tts_core::modes::{ComputeType, WhisperTask};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::BeamSize;

/// Anything shorter than this cannot hold a word.
///
/// 0.7 used the same threshold and returned `""`, which the caller could not
/// tell from silence. The number is not the improvement; saying which one it
/// was is.
const TOO_SHORT: Duration = Duration::from_millis(100);

/// What `faster-whisper` computes for itself and `CTranslate2` insists on
/// reading. These are Whisper's own constants, not a tuning choice.
const PREPROCESSOR_CONFIG: &str = r#"{
  "chunk_length": 30,
  "feature_extractor_type": "WhisperFeatureExtractor",
  "feature_size": 80,
  "hop_length": 160,
  "n_fft": 400,
  "n_samples": 480000,
  "nb_max_frames": 3000,
  "padding_side": "right",
  "padding_value": 0.0,
  "processor_class": "WhisperProcessor",
  "return_attention_mask": false,
  "sampling_rate": 16000
}"#;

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
#[non_exhaustive]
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
    /// Whisper's own translate task, which this build cannot ask for yet.
    ///
    /// `ct2rs::Whisper::generate` builds its decoder prompt as
    /// `[<|startoftranscript|>, <|xx|>, <|transcribe|>]` with the task token
    /// **hard-coded**, so there is no argument that reaches it. Driving
    /// `ct2rs::sys::Whisper` with our own prompt is the fix, and it means
    /// owning the mel spectrogram as well — the same conclusion M0 reached
    /// about Piper, for the same reason.
    ///
    /// This variant exists so that asking for it fails with a sentence rather
    /// than quietly transcribing and reporting a translation, which is exactly
    /// the class of failure this rewrite is for.
    #[error(
        "translating with the recogniser is not available in this build. \
         Use the downloaded translation models instead."
    )]
    CannotTranslateYet,
}

/// A loaded Whisper model.
///
/// Holding one means the weights parsed and the tokenizer loaded — not that a
/// directory exists, which is what 0.7 checked.
#[derive(Debug)]
#[non_exhaustive]
pub struct Recogniser {
    whisper: Whisper,
    name: String,
}

impl Recogniser {
    /// Load a converted Whisper model.
    ///
    /// # Errors
    ///
    /// [`RecogniseFault::CannotPrepare`] when the directory needs the
    /// preprocessor file and will not take one, or
    /// [`RecogniseFault::WillNotLoad`] when `CTranslate2` refuses it.
    pub fn load(
        directory: &Path,
        device: Device,
        compute: ComputeType,
    ) -> Result<Self, RecogniseFault> {
        ensure_preprocessor(directory)?;

        // A foreign struct literal, which our own tenet forbids for our types.
        // `ct2rs::Config` has public fields and no constructor; the update
        // syntax at least means a field added upstream does not silently
        // become whatever we happened to write here.
        let config = Config {
            device,
            compute_type: to_ct2(compute),
            ..Config::default()
        };

        let whisper =
            Whisper::new(directory, config).map_err(|why| RecogniseFault::WillNotLoad {
                path: directory.display().to_string(),
                why: why.to_string(),
            })?;

        let name = directory.file_name().map_or_else(
            || directory.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        tracing::info!(model = %name, ?device, "recognition model loaded");
        Ok(Self { whisper, name })
    }

    /// The directory name, which is what [`voice2tts_core::plan::Recogniser`]
    /// reads to work out what this model can be asked to do.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this model can hear anything but English.
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.whisper.is_multilingual()
    }

    /// The rate this model needs, which is 16 kHz for every Whisper there is.
    #[must_use]
    pub fn rate(&self) -> SampleRate {
        u32::try_from(self.whisper.sampling_rate())
            .ok()
            .and_then(|hz| SampleRate::try_new(hz).ok())
            .unwrap_or_else(SampleRate::recognition)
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

        match task {
            WhisperTask::Transcribe => {}
            WhisperTask::Translate => return Err(RecogniseFault::CannotTranslateYet),
        }

        let options = WhisperOptions {
            beam_size: usize::from(beam.into_inner()),
            suppress_blank: true,
            ..WhisperOptions::default()
        };

        // The language given to Whisper is the SOURCE — what is being spoken,
        // not what should come out. `Heard` rather than a `&str` is the type
        // saying so, and the reason a `Spoken` cannot be passed here by
        // accident.
        let source = language.language().code();
        let segments = self
            .whisper
            .generate(audio.samples(), Some(source), false, &options)
            .map_err(|why| RecogniseFault::Failed(why.to_string()))?;

        let text = segments.join(" ").trim().to_owned();
        if text.is_empty() {
            tracing::debug!(seconds = held.as_secs_f32(), "real audio, no words");
            return Ok(Transcript::Silence);
        }
        Ok(Transcript::Words(text))
    }
}

/// Make sure `preprocessor_config.json` is there, writing it if it is not.
///
/// A load, not a query, so writing is legitimate — but it writes only the file
/// `CTranslate2` demands and only when it is absent, and a read-only directory
/// produces an error naming the fix rather than a message about a file the user
/// has never heard of.
fn ensure_preprocessor(directory: &Path) -> Result<(), RecogniseFault> {
    let file = directory.join("preprocessor_config.json");
    if file.is_file() {
        return Ok(());
    }
    fs::write(&file, PREPROCESSOR_CONFIG).map_err(|why| RecogniseFault::CannotPrepare {
        path: directory.display().to_string(),
        why: why.to_string(),
    })?;
    tracing::info!(
        model = %directory.display(),
        "wrote the preprocessor config CTranslate2 needs and this model does not ship"
    );
    Ok(())
}

/// Our quantisation choice, in `CTranslate2`'s spelling.
///
/// `Auto` is theirs too: float16 on CUDA, int8 on CPU. Naming it rather than
/// choosing for them means a future `CTranslate2` that picks better does so.
const fn to_ct2(compute: ComputeType) -> Ct2ComputeType {
    match compute {
        ComputeType::Auto => Ct2ComputeType::DEFAULT,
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

    /// The message has to name what to do. "`preprocessor_config.json` missing"
    /// on its own means nothing to somebody who downloaded a model.
    #[test]
    fn a_read_only_model_directory_says_what_to_do_about_it() {
        let fault = RecogniseFault::CannotPrepare {
            path: "C:/Program Files/Voice2TTS/models/small".to_owned(),
            why: "access is denied".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("Re-download"), "{said}");
    }
}
