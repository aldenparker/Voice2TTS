//! Does `ct2rs` build, link and run -- CPU, and then CUDA?
//!
//! This is the check the whole spike exists for. Everything else has a plausible
//! alternative; CTranslate2 carries both recognition and translation, and it is
//! the only dependency here that compiles a large C++ project from source.
//!
//! # Two layout facts found here, worth carrying into `models`
//!
//! 1. `Whisper::new` reads `preprocessor_config.json` from the model directory,
//!    and the Systran faster-whisper models 0.7 used **do not ship one** --
//!    faster-whisper computes the mel spectrogram itself. So a Systran model
//!    needs that file written beside it, or the lower-level `ct2rs::sys::Whisper`
//!    used with our own mel.
//!
//! 2. The translation pairs 0.7 published put the model in a `model/`
//!    subdirectory with `source.spm` and `target.spm` beside it, one level up.
//!    `Translator::new` expects to find both in one place.
//!
//! Neither is a blocker. Both are the kind of thing that costs an afternoon in
//! M4 if it is discovered there instead of here.

use std::fs;
use std::path::{Path, PathBuf};

use ct2rs::{Config, Device};
use ct2rs::{TranslationOptions, Translator, Whisper, WhisperOptions};

use crate::{Outcome, paths};

/// What faster-whisper uses, and what CTranslate2's mel expects.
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

pub fn whisper() -> Outcome {
    transcribe(Device::CPU)
}

/// The claim the GPU decision rests on: one binary, CUDA loaded at runtime.
///
/// Run twice in one process. If `Device::CUDA` works, the dynamic load found
/// the runtime libraries. If it fails while CPU succeeds, the binary is still
/// perfectly usable -- which is the property, not a consolation.
pub fn cuda() -> Outcome {
    let on_gpu = transcribe(Device::CUDA);
    let on_cpu = transcribe(Device::CPU);

    match (on_gpu, on_cpu) {
        (Outcome::Pass(gpu), Outcome::Pass(cpu)) => Outcome::Pass(format!(
            "CUDA: {gpu} | CPU: {cpu} -- one binary, both devices"
        )),
        (Outcome::Fail(gpu), Outcome::Pass(cpu)) => Outcome::Fail(format!(
            "CUDA refused ({gpu}) but CPU worked ({cpu}). \
             The fallback is the point, so this is only a failure if the \
             runtime libraries ARE present -- check {}",
            paths::cuda_runtime()
                .map_or_else(|| "nowhere: none found".to_owned(), |p| p.display().to_string())
        )),
        (_, Outcome::Fail(cpu)) => Outcome::Fail(format!("CPU itself failed: {cpu}")),
        (gpu, _) => gpu,
    }
}

fn transcribe(device: Device) -> Outcome {
    let Some(root) = paths::bundled() else {
        return Outcome::Skip("no models directory; set V2T_SPIKE_MODELS".into());
    };
    let source = root.join("whisper").join("base.en");
    if !source.join("model.bin").is_file() {
        return Outcome::Skip(format!("no model at {}", source.display()));
    }

    let model = match staged(&source) {
        Ok(p) => p,
        Err(e) => return Outcome::Fail(format!("cannot stage the model: {e}")),
    };

    let config = Config { device, ..Default::default() };
    let whisper = match Whisper::new(&model, config) {
        Ok(w) => w,
        Err(e) => return Outcome::Fail(format!("{device:?}: will not load: {e}")),
    };

    // A second of a 440 Hz tone. Whisper will not find words in it, and that is
    // fine: this proves the graph runs end to end on this device, not that the
    // model is accurate. Accuracy is M2's problem, with real audio.
    let rate = whisper.sampling_rate() as u32;
    let samples: Vec<f32> = (0..rate)
        .map(|i| {
            let t = i as f32 / rate as f32;
            (t * 440.0 * std::f32::consts::TAU).sin() * 0.2
        })
        .collect();

    match whisper.generate(&samples, Some("en"), false, &WhisperOptions::default()) {
        Ok(text) => Outcome::Pass(format!("{device:?} ran, {} segment(s)", text.len())),
        Err(e) => Outcome::Fail(format!("{device:?}: inference failed: {e}")),
    }
}

/// Copy the model somewhere writable and add the file ct2rs expects.
///
/// Not a hack to be embarrassed about -- it is the finding. 0.8's model handling
/// has to either write this file at download time or drive the lower-level API.
fn staged(source: &Path) -> anyhow::Result<PathBuf> {
    let staged = std::env::temp_dir().join("voice2tts-spike-whisper");
    fs::create_dir_all(&staged)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let to = staged.join(entry.file_name());
            if !to.exists() {
                fs::copy(entry.path(), to)?;
            }
        }
    }
    let preprocessor = staged.join("preprocessor_config.json");
    if !preprocessor.exists() {
        fs::write(preprocessor, PREPROCESSOR_CONFIG)?;
    }
    Ok(staged)
}

pub fn translate() -> Outcome {
    let Some(root) = paths::translate() else {
        return Outcome::Skip("no translation pairs; set V2T_SPIKE_TRANSLATE".into());
    };
    let pair = root.join("en_de");
    if !pair.join("model").join("model.bin").is_file() {
        return Outcome::Skip(format!("no en_de pair at {}", pair.display()));
    }

    // 0.7 published the model one directory below its tokenizers. Put them
    // together, which is what Translator::new expects.
    let flat = match flattened(&pair) {
        Ok(p) => p,
        Err(e) => return Outcome::Fail(format!("cannot stage the pair: {e}")),
    };

    let translator = match Translator::new(&flat, &Config::default()) {
        Ok(t) => t,
        Err(e) => return Outcome::Fail(format!("will not load: {e}")),
    };

    let source = ["Hello, can you hear me?"];
    match translator.translate_batch(&source, &TranslationOptions::default(), None) {
        Ok(out) => match out.first() {
            Some((text, _)) if !text.trim().is_empty() => {
                Outcome::Pass(format!("{:?} -> {text:?}", source[0]))
            }
            _ => Outcome::Fail("translated to nothing at all".into()),
        },
        Err(e) => Outcome::Fail(format!("translation failed: {e}")),
    }
}

fn flattened(pair: &Path) -> anyhow::Result<PathBuf> {
    let flat = std::env::temp_dir().join("voice2tts-spike-en_de");
    fs::create_dir_all(&flat)?;
    for from in [pair.to_path_buf(), pair.join("model")] {
        for entry in fs::read_dir(&from)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                let to = flat.join(entry.file_name());
                if !to.exists() {
                    fs::copy(entry.path(), to)?;
                }
            }
        }
    }
    Ok(flat)
}
