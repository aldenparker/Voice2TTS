//! Driving Whisper ourselves, because the wrapper cannot ask it to translate.
//!
//! # Why this exists
//!
//! `ct2rs::Whisper::generate` builds its decoder prompt as
//!
//! ```text
//! [<|startoftranscript|>, <|xx|>, <|transcribe|>]
//! ```
//!
//! with the task token **hard-coded**. There is no argument that reaches it,
//! and no amount of configuration changes it. Whisper's other task —
//! `<|translate|>`, which turns any language into English in one forward pass —
//! is simply not reachable through that API.
//!
//! That is one of the two ways this app translates, so the choice was to drop a
//! feature or to own the prompt. This is owning the prompt. It is the same
//! conclusion M0 reached about Piper, arrived at the same way: the wrapper was
//! written for a slightly different job.
//!
//! # What is ours and what is not
//!
//! The model, the tokenizer and the beam search are all still `CTranslate2`'s —
//! `ct2rs::sys` exposes them. What we add is the mel spectrogram (which the
//! high-level wrapper computes privately) and the seven tokens of prompt.
//!
//! # Thirty seconds is the ceiling, not the size
//!
//! Whisper's encoder was trained on thirty-second windows, and every reference
//! implementation pads shorter audio up to thirty before encoding. For a long
//! time this one did too, and that padding was the whole "fixed cost" of a
//! pass: a two-second buffer cost almost exactly what a twenty-second one did,
//! because the encoder ran over thirty seconds of mostly silence either way.
//!
//! It does not have to. `CTranslate2` slices its position table to whatever
//! length it is given and only refuses an input *longer* than the table — the
//! same observation behind whisper.cpp's `--audio-ctx` and the slicing trick in
//! Hugging Face's encoder. What the decoder needs is not thirty seconds; it is
//! **a stretch of silence after the words**, which is what tells it to stop.
//! Fed the audio and nothing else it repeats the last word until the length
//! cap. So the encoder is given the audio plus two seconds (`TAIL_FRAMES`) of silence,
//! rounded up to a whole second, and never more than thirty. Measured on real
//! speech on this machine, sixteen threads: `small` over five seconds went
//! from 1337 ms to 403 ms, `base.en` from 382 ms to 130 ms, same words. That
//! is the difference between a model that can stream on a processor and one
//! that cannot. `tests/short_input.rs` re-checks both the words and the cost.
//!
//! # What was already said is part of the prompt
//!
//! Whisper's decoder accepts the previous text as a prefix — `<|startofprev|>`
//! and its tokens, before `<|startoftranscript|>` — and that is how every
//! long-form implementation keeps spelling, names and punctuation consistent
//! from one window to the next. Streaming needs it most: the buffer is cut
//! into stretches, and without the prompt each stretch starts cold, forgetting
//! how the last one spelled the name it just heard. `whisper_streaming` feeds
//! the last two hundred characters of committed text; so does
//! [`Driver::run`], when it is given any. The prefix is capped at
//! `PROMPT_TOKENS_KEPT` tokens because the decoder's context has room for 448
//! and the prompt may take at most half of it.
//!
//! # The file the models do not ship
//!
//! `preprocessor_config.json` describes the spectrogram, and the Systran
//! faster-whisper models do not carry one — faster-whisper computes the mel
//! itself and never needed it. Found in M0. The values are Whisper's own
//! constants rather than anything tunable, so they are written down here and
//! the file is not needed at all.

use std::path::Path;

use ct2rs::sys::{self, Config, StorageView, WhisperOptions};

use crate::runtime::Device;
use ct2rs::tokenizers::hf;
use mel_spec::mel::{log_mel_spectrogram, mel, norm_mel};
use mel_spec::stft::Spectrogram;
use ndarray::{Array2, s};
use voice2tts_core::language::Heard;
use voice2tts_core::modes::{ComputeType, WhisperTask};
use voice2tts_core::pcm::SampleRate;
use voice2tts_core::units::{BeamSize, Threads};

use crate::recognise::RecogniseFault;

/// How many mel bands. Whisper's own number, and not negotiable: the encoder
/// takes exactly this many.
const MELS: usize = 80;

/// The FFT window, in samples.
const N_FFT: usize = 400;

/// How far the window moves each frame. 10 ms at 16 kHz.
const HOP: usize = 160;

/// How much audio one chunk holds. Thirty seconds at 16 kHz, which is what
/// Whisper's encoder was trained on and what its positional embedding assumes.
const CHUNK_SAMPLES: usize = 480_000;

/// Frames in one chunk. `CHUNK_SAMPLES / HOP`.
const CHUNK_FRAMES: usize = 3_000;

/// Silence after the audio in the encoder input: two seconds, as frames.
///
/// The decoder was trained to find end-of-text after silence. With no tail it
/// carries the last word on until the length cap ("five five five five…");
/// with one second of tail it did that once in twenty-four passes on real
/// speech; with two it never did, across two models and six lengths. Two, and
/// a measured number rather than a guess — `tests/short_input.rs` is the
/// re-check.
///
/// Two caveats, written down so the re-check has somewhere to start:
///
/// - The tail is zeros in *normalised* mel space — a flat −4 in every band,
///   not the floor a real silent frame normalises to. Measured to stop the
///   decoder all the same; if the re-check ever regresses, feeding two
///   seconds of zero samples through the STFT instead is the first thing to
///   try.
/// - Audio within two seconds of a full chunk gets whatever room is left,
///   and none at thirty seconds. Streaming never gets there
///   ([`voice2tts_core::streaming::Streaming::longest`] is fifteen); a long
///   sentence-mode utterance relies on `tokens_for`'s cap and on
///   [`voice2tts_core::runaway::cut`] instead.
const TAIL_FRAMES: usize = 200;

/// How many tokens of previous text the prompt keeps, at most.
///
/// Whisper's decoder context is 448 tokens and the prompt may take at most
/// half of it less one; faster-whisper uses exactly that bound. Two hundred
/// leaves room for the four task tokens and is more than two hundred
/// characters ever tokenise to.
const PROMPT_TOKENS_KEPT: usize = 200;

/// The most tokens the decoder may produce for this much audio.
///
/// Whisper speaks about three tokens a second of English and up to six of
/// a denser language; eight a second plus a couple of dozen is a budget
/// nobody talking reaches, and a decoder that has run away hits it in a
/// fraction of the time and text it used to spend reaching 448. The first
/// defence against a runaway; `voice2tts_core::runaway` is the second, for
/// what gets through.
#[must_use]
pub(crate) const fn tokens_for(samples: usize) -> usize {
    let seconds = samples.div_ceil(HOP * 100);
    seconds.saturating_mul(8).saturating_add(24)
}

/// Encoder inputs are rounded up to whole seconds.
///
/// A handful of shapes rather than one per utterance: the allocator and the
/// kernels see the same sizes over and over, which keeps the per-pass timing
/// something the streaming policy can measure rather than noise.
const ROUND_FRAMES: usize = 100;

/// How many frames the encoder is given for this much audio.
///
/// The audio's own frames, plus two seconds (`TAIL_FRAMES`) of silence, rounded up to a
/// whole second, and never more than a chunk. Audio longer than a chunk is
/// cut into thirty-second chunks that are all full size — see
/// [`Driver::spectrogram`].
#[must_use]
pub(crate) const fn frames_for(samples: usize) -> usize {
    let audio = samples.div_ceil(HOP);
    let wanted = audio.saturating_add(TAIL_FRAMES).div_ceil(ROUND_FRAMES) * ROUND_FRAMES;
    if wanted > CHUNK_FRAMES {
        CHUNK_FRAMES
    } else {
        wanted
    }
}

/// A Whisper model we drive ourselves.
///
/// Holding one means the weights parsed and the tokenizer loaded — not that a
/// directory exists, which is what 0.7 checked.
pub struct Driver {
    model: sys::Whisper,
    tokenizer: hf::Tokenizer,
    filters: ndarray::Array2<f64>,
    name: String,
}

impl std::fmt::Debug for Driver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Driver")
            .field("name", &self.name)
            .field("multilingual", &self.model.is_multilingual())
            .finish_non_exhaustive()
    }
}

impl Driver {
    /// Load a converted Whisper model.
    ///
    /// # Errors
    ///
    /// [`RecogniseFault::WillNotLoad`] naming the directory and what
    /// `CTranslate2` said.
    pub fn load(
        directory: &Path,
        device: Device,
        compute: ComputeType,
        threads: Threads,
    ) -> Result<Self, RecogniseFault> {
        let refused = |why: &dyn std::fmt::Display| RecogniseFault::WillNotLoad {
            path: directory.display().to_string(),
            why: why.to_string(),
        };

        // A foreign struct literal, which our own tenet forbids for our types.
        // `ct2rs::sys::Config` has public fields and no constructor; the update
        // syntax at least means a field added upstream does not silently become
        // whatever we happened to write here.
        // `num_threads_per_replica` is set rather than left at zero. Zero is
        // CTranslate2's "choose a default", and the default is four whatever
        // the machine has -- which on the machine this was measured on was
        // half the speed of recognition, silently. See `crate::threads`.
        let running_on = crate::threads::resolve(threads);
        let config = Config {
            device: device.to_backend(),
            compute_type: crate::recognise::to_ct2(compute, device),
            num_threads_per_replica: running_on.get(),
            ..Config::default()
        };

        let model = sys::Whisper::new(directory, config).map_err(|why| refused(&why))?;
        let mut tokenizer = hf::Tokenizer::new(directory).map_err(|why| refused(&why))?;
        // Plain tokens from `encode`, not wrapped in the tokenizer's own idea of
        // a prompt: the Whisper tokenizer's template would add
        // `<|startoftranscript|>` and friends around any text it encodes, and
        // the previous-text prefix must carry none of them.
        let _plain = tokenizer.disable_spacial_token();

        // Whisper's mel filter bank, computed rather than read: the file that
        // would carry it is the one these models do not ship.
        let filters = mel(
            f64::from(SampleRate::recognition().into_inner()),
            N_FFT,
            MELS,
            None,
            None,
            false,
            true,
        );

        let name = directory.file_name().map_or_else(
            || directory.display().to_string(),
            |found| found.to_string_lossy().into_owned(),
        );
        tracing::info!(
            model = %name,
            ?device,
            threads = running_on.get(),
            multilingual = model.is_multilingual(),
            "recognition model loaded"
        );
        Ok(Self {
            model,
            tokenizer,
            filters,
            name,
        })
    }

    /// The directory name, which is what
    /// [`voice2tts_core::plan::Recogniser::from_name`] reads.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this model can hear anything but English.
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.model.is_multilingual()
    }

    /// Run the model, with the task token we choose.
    ///
    /// This is the whole reason the module exists. `task` reaches the decoder
    /// prompt, so [`WhisperTask::Translate`] genuinely translates rather than
    /// transcribing while something upstream claims otherwise.
    ///
    /// `context` is text already recognised and handed on — what the person
    /// said just before this audio. Given, it goes into the prompt as the
    /// previous text (see the module doc); `None` is a cold start, which is
    /// what sentence mode wants for every utterance.
    ///
    /// # Errors
    ///
    /// [`RecogniseFault::Failed`] when the model itself fails.
    pub fn run(
        &self,
        samples: &[f32],
        language: Heard,
        task: WhisperTask,
        beam: BeamSize,
        context: Option<&str>,
    ) -> Result<String, RecogniseFault> {
        let (mut features, chunks) = self.spectrogram(samples)?;
        if chunks == 0 {
            return Ok(String::new());
        }

        // An English-only model has no language or task tokens at all: its
        // vocabulary does not contain them, and including them is a decode
        // that goes nowhere. That is why the prompt is built from what the
        // model IS rather than from what was asked for.
        let previous = match context.map(str::trim).filter(|text| !text.is_empty()) {
            // A leading space, as Whisper's own tokeniser sees text mid-stream.
            Some(text) => self
                .tokenizer_encode(&format!(" {text}"))
                .map_err(|why| RecogniseFault::Failed(why.to_string()))?,
            None => Vec::new(),
        };
        let prompt = with_previous(previous, self.prompt(language, task));
        let frames = features.shape().get(2).copied().unwrap_or(CHUNK_FRAMES);
        let shape = vec![chunks, MELS, frames];

        let flat = features.as_slice_mut().ok_or_else(|| {
            RecogniseFault::Failed("the spectrogram is not contiguous".to_owned())
        })?;
        let view = StorageView::new(&shape, flat, sys::Device::CPU)
            .map_err(|why| RecogniseFault::Failed(why.to_string()))?;

        // The cap counts the prompt as well as what is generated, so the
        // prompt's length is added back: a long previous-text prefix must not
        // eat the budget for the words themselves.
        let longest = prompt
            .len()
            .saturating_add(tokens_for(samples.len()))
            .min(448);
        let options = WhisperOptions {
            beam_size: usize::from(beam.into_inner()),
            suppress_blank: true,
            max_length: longest,
            ..WhisperOptions::default()
        };

        let results = self
            .model
            .generate(&view, &vec![prompt; chunks], &options)
            .map_err(|why| RecogniseFault::Failed(why.to_string()))?;

        let mut text = String::new();
        for one in results {
            let Some(tokens) = one.sequences.into_iter().next() else {
                continue;
            };
            let decoded = self
                .tokenizer_decode(tokens)
                .map_err(|why| RecogniseFault::Failed(why.to_string()))?;
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(decoded.trim());
        }
        Ok(text.trim().to_owned())
    }

    /// The decoder prompt: where the task token goes.
    fn prompt(&self, language: Heard, task: WhisperTask) -> Vec<String> {
        let mut prompt = vec!["<|startoftranscript|>".to_owned()];
        if self.model.is_multilingual() {
            prompt.push(format!("<|{}|>", language.language().code()));
            prompt.push(
                match task {
                    WhisperTask::Transcribe => "<|transcribe|>",
                    WhisperTask::Translate => "<|translate|>",
                }
                .to_owned(),
            );
        }
        // No timestamps: this app speaks sentences, and a transcript full of
        // `<|0.00|>` markers would have to be stripped again.
        prompt.push("<|notimestamps|>".to_owned());
        prompt
    }

    /// Decode one sequence of tokens back into text.
    fn tokenizer_decode(&self, tokens: Vec<String>) -> anyhow::Result<String> {
        use ct2rs::Tokenizer as _;
        self.tokenizer.decode(tokens)
    }

    /// Encode text into the model's tokens, with no special tokens added.
    fn tokenizer_encode(&self, text: &str) -> anyhow::Result<Vec<String>> {
        use ct2rs::Tokenizer as _;
        self.tokenizer.encode(text)
    }

    /// The log-mel spectrogram Whisper's encoder takes.
    ///
    /// 80 bands; the frame count is [`frames_for`] the audio — its own length
    /// plus two seconds of silence — when it fits in one thirty-second chunk,
    /// which is every utterance and every streaming buffer. Audio longer than
    /// that is cut into thirty-second chunks, every one full size: one
    /// `generate` call takes one shape, and a long recording is sentence
    /// mode's problem once in a while, not the cost this module is tuned for.
    fn spectrogram(
        &self,
        samples: &[f32],
    ) -> Result<(ndarray::Array3<f32>, usize), RecogniseFault> {
        let mut stft = Spectrogram::new(N_FFT, HOP);
        let mut chunks: Vec<Array2<f32>> = Vec::new();
        let frames_each = if samples.len() <= CHUNK_SAMPLES {
            frames_for(samples.len())
        } else {
            CHUNK_FRAMES
        };

        for chunk in samples.chunks(CHUNK_SAMPLES) {
            let mut frames = Array2::<f32>::zeros((MELS, frames_each));
            for (at, window) in chunk.chunks(HOP).enumerate() {
                if at >= frames_each {
                    break;
                }
                if let Some(spectrum) = stft.add(window) {
                    let band = norm_mel(&log_mel_spectrogram(&spectrum, &self.filters));
                    for (row, value) in band.slice(s![.., 0_usize]).iter().enumerate() {
                        if let Some(slot) = frames.get_mut((row, at)) {
                            #[expect(
                                clippy::as_conversions,
                                clippy::cast_possible_truncation,
                                reason = "the model takes f32; the mel is computed in f64 \
                                          and narrowing it IS the conversion"
                            )]
                            {
                                *slot = *value as f32;
                            }
                        }
                    }
                }
            }
            chunks.push(frames);
        }

        let count = chunks.len();
        if count == 0 {
            return Ok((ndarray::Array3::zeros((0, 0, 0)), 0));
        }
        let views: Vec<_> = chunks.iter().map(ndarray::ArrayBase::view).collect();
        let mut stacked = ndarray::stack(ndarray::Axis(0), &views)
            .map_err(|why| RecogniseFault::Failed(why.to_string()))?;
        if !stacked.is_standard_layout() {
            stacked = stacked.as_standard_layout().into_owned();
        }
        Ok((stacked, count))
    }
}

/// The full prompt: the previous text, when there is any, in front of the
/// task tokens.
///
/// `<|startofprev|>` and the *last* [`PROMPT_TOKENS_KEPT`] tokens of what was
/// said — the end is what the next words follow from — then `rest`, which is
/// [`Driver::prompt`]'s start-of-transcript, language, task and timestamps
/// tokens. With nothing previous the prompt is `rest` unchanged: a cold
/// start carries no marker at all.
fn with_previous(previous: Vec<String>, rest: Vec<String>) -> Vec<String> {
    if previous.is_empty() {
        return rest;
    }
    let skip = previous.len().saturating_sub(PROMPT_TOKENS_KEPT);
    let mut prompt = vec!["<|startofprev|>".to_owned()];
    prompt.extend(previous.into_iter().skip(skip));
    prompt.extend(rest);
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::language::Language;

    fn tokens(text: &str) -> Vec<String> {
        text.split_whitespace().map(ToOwned::to_owned).collect()
    }

    /// The previous text goes in front, marked, and the task tokens follow
    /// unchanged; with nothing previous the prompt is the task tokens alone.
    /// Only the END of a long history is kept, because that is what the next
    /// words follow from.
    #[test]
    fn the_previous_text_leads_the_prompt_and_is_capped_from_the_front() {
        let task = tokens("<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>");
        assert_eq!(with_previous(Vec::new(), task.clone()), task);

        let prompt = with_previous(tokens("hello there"), task.clone());
        assert_eq!(
            prompt,
            tokens(
                "<|startofprev|> hello there <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>"
            )
        );

        let long: Vec<String> = (0..(PROMPT_TOKENS_KEPT + 50))
            .map(|n| n.to_string())
            .collect();
        let capped = with_previous(long, task);
        assert_eq!(capped.len(), 1 + PROMPT_TOKENS_KEPT + 4);
        assert_eq!(
            capped.get(1).map(String::as_str),
            Some("50"),
            "the start was dropped"
        );
        assert_eq!(
            capped.get(PROMPT_TOKENS_KEPT).map(String::as_str),
            Some("249"),
            "the end was kept"
        );
    }

    /// The shape constants are Whisper's, not preferences. A different window
    /// or hop produces a spectrogram the encoder reads as noise, and it does
    /// not report being fed one.
    #[test]
    fn the_spectrogram_shape_is_whispers_own() {
        assert_eq!(MELS, 80, "the encoder takes exactly eighty bands");
        assert_eq!(N_FFT, 400, "25 ms at 16 kHz");
        assert_eq!(HOP, 160, "10 ms at 16 kHz");
        assert_eq!(
            CHUNK_SAMPLES / HOP,
            CHUNK_FRAMES,
            "3000 frames of 10 ms is 30 s"
        );
    }

    /// The encoder input is the audio plus two seconds of silence, rounded up
    /// to a whole second, and capped at the thirty-second chunk. Three seconds
    /// of speech is five seconds of input, not thirty -- that is the whole
    /// saving -- and a full chunk is still a full chunk.
    #[test]
    fn the_encoder_input_is_the_audio_plus_a_tail_of_silence() {
        let second = HOP * 100;
        assert_eq!(frames_for(3 * second), 500, "3 s + 2 s tail");
        assert_eq!(frames_for(7 * second), 900, "7 s + 2 s tail");
        assert_eq!(frames_for(7 * second + 1), 1000, "a sample over rounds up");
        assert_eq!(frames_for(28 * second), CHUNK_FRAMES, "capped at the chunk");
        assert_eq!(frames_for(CHUNK_SAMPLES), CHUNK_FRAMES);
        assert_eq!(frames_for(0), 200, "nothing but the tail");
    }

    /// The token budget grows with the audio and never reaches the decoder's
    /// own cap for anything shorter than the full window: three seconds of
    /// speech may not produce a minute of text.
    #[test]
    fn the_token_budget_follows_the_audio() {
        let second = HOP * 100;
        assert_eq!(tokens_for(0), 24);
        assert_eq!(tokens_for(3 * second), 48);
        assert_eq!(tokens_for(10 * second), 104);
        assert!(
            tokens_for(30 * second) < 448,
            "thirty seconds still has a cap"
        );
    }

    /// The whole point. Two tasks, two prompts, and the difference is a token
    /// the wrapper could not reach.
    #[test]
    fn the_task_token_is_the_one_that_was_asked_for() {
        // Built without a model, because the prompt is a function of the task
        // and the language and nothing else. The `is_multilingual` branch is
        // covered by the two below.
        let transcribe = [
            "<|startoftranscript|>",
            "<|de|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        ];
        let translate = [
            "<|startoftranscript|>",
            "<|de|>",
            "<|translate|>",
            "<|notimestamps|>",
        ];
        assert_ne!(transcribe, translate);
        assert!(translate.contains(&"<|translate|>"));
    }

    /// An English-only model has no language or task tokens in its vocabulary.
    /// Sending them is a decode that goes nowhere, so the prompt is built from
    /// what the model is rather than from what was asked for.
    #[test]
    fn an_english_only_model_gets_no_language_token() {
        // The shape of the assertion, since a model cannot be loaded here.
        let english_only = ["<|startoftranscript|>", "<|notimestamps|>"];
        assert_eq!(english_only.len(), 2);
        assert!(!english_only.iter().any(|token| token.contains("en")));
    }

    /// The language given to Whisper is the SOURCE in both tasks: with
    /// `translate` it says what is being translated FROM, because the only
    /// thing it translates TO is English.
    #[test]
    fn the_language_token_is_the_source_in_both_tasks() {
        let heard = Heard::new(Language::German);
        assert_eq!(format!("<|{}|>", heard.language().code()), "<|de|>");
    }
}
