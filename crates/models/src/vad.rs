//! Silero, which says how likely 32 ms of audio is to be speech.
//!
//! The model and nothing else. What to *do* with a stream of probabilities is
//! [`voice2tts_core::endpoint`], which is arithmetic and needs no download —
//! see the module documentation there for why the two are apart.
//!
//! # Two things that fail silently if you get them wrong
//!
//! **The window must be exactly [`WINDOW`] samples.** The ONNX input shape is
//! dynamic, so a different size is not an error. It returns near-zero
//! probabilities for even loud speech, and the app simply never hears anybody.
//!
//! **The previous window's last 64 samples must be prepended.** Same failure,
//! same silence. Measured in 0.7: clear speech scored 0.93 with the context and
//! **0.003** without it — which is not "slightly worse", it is the difference
//! between working and not, with nothing anywhere reporting a problem.
//!
//! Both are handled here and neither is a parameter, because a parameter is a
//! thing somebody can get wrong.

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use voice2tts_core::endpoint::{Probability, WINDOW};
use voice2tts_core::pcm::SampleRate;

use crate::fetch::{self, FetchFault, Wanted};
use crate::runtime::Onnx;

/// The Silero release this build is tested against.
///
/// v5, not v6. The window size, the 64-sample context and the state shape here
/// are all v5's, and v6 changes them — so moving this pin means changing
/// [`WINDOW`] in `core` too, and that is a deliberate piece of work rather
/// than a version bump.
const SILERO_TAG: &str = "v5.1.2";

/// The model's file name, both upstream and on disk.
/// The detector's file name, spelled once.
///
/// `pub` because [`crate::vad::fetch()`] writes it and the engine's `Places`
/// has to look for the same name — three hand-spelled copies of this string
/// existed before it was exported.
pub const SILERO_FILE: &str = "silero_vad.onnx";

/// Its SHA-256, taken from the file that was downloaded and run.
const SILERO_SHA256: &str =
    "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f";

/// Fetch the Silero model into a directory, if it is not already there.
///
/// Two megabytes, and the reason 0.7 used the raw ONNX model rather than the
/// `silero-vad` package: that package pulls in `PyTorch`, which is 2.5 GB to run
/// a 2 MB model.
///
/// # Errors
///
/// [`FetchFault`] naming the URL or the path.
pub fn fetch(into: &Path) -> Result<std::path::PathBuf, FetchFault> {
    let model = into.join(SILERO_FILE);
    let url = format!(
        "https://github.com/snakers4/silero-vad/raw/{SILERO_TAG}/src/silero_vad/data/{SILERO_FILE}"
    );
    fetch::one(&Wanted::new(url, model.clone(), SILERO_SHA256))?;
    Ok(model)
}

/// Samples of the previous window that must be prepended to this one.
///
/// See the module documentation. Not a tuning knob: the model was trained this
/// way and it does not report being fed otherwise.
const CONTEXT: usize = 64;

/// The size of the recurrent state Silero v5 carries between windows.
const STATE: [usize; 3] = [2, 1, 128];

/// Why voice detection is not available.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VadFault {
    /// The model would not load.
    #[error("{path} is not a usable Silero model: {why}")]
    WillNotLoad {
        /// Which file.
        path: String,
        /// What ONNX Runtime said.
        why: String,
    },
    /// A window of the wrong size.
    ///
    /// A fault rather than a shrug, because the model does not report it: it
    /// returns near-zero probabilities and the app goes deaf.
    #[error("Silero needs exactly {WINDOW} samples per window and was given {given}")]
    WrongWindow {
        /// How many arrived.
        given: usize,
    },
    /// The model ran and failed.
    #[error("voice detection failed: {0}")]
    Failed(String),
}

/// A loaded Silero model, with its own recurrent state.
///
/// Not `Clone` and not shared: the state is a memory of the audio it has just
/// heard, so two callers sharing one would each be told about the other's
/// sound. One per listening stage.
#[derive(Debug)]
#[non_exhaustive]
pub struct Silero {
    session: Session,
    /// The recurrent state, carried window to window.
    state: Vec<f32>,
    /// The tail of the previous window.
    context: Vec<f32>,
}

impl Silero {
    /// Load the model.
    ///
    /// Takes [`Onnx`] rather than assuming the runtime is up, so forgetting to
    /// load it is a compile error rather than a hang.
    ///
    /// # Errors
    ///
    /// [`VadFault::WillNotLoad`] naming the file and what ONNX Runtime said.
    pub fn load(model: &Path, _runtime: Onnx) -> Result<Self, VadFault> {
        // `ort`'s error type carries the builder it came from, so one closure
        // cannot serve every step. Generic over that parameter, it can.
        let refused = |why: &dyn std::fmt::Display| VadFault::WillNotLoad {
            path: model.display().to_string(),
            why: why.to_string(),
        };
        let session = Session::builder()
            .map_err(|why| refused(&why))?
            // One thread each way. This runs once per 32 ms on a two-megabyte
            // model; letting ONNX Runtime spin up a pool per session buys
            // nothing and adds scheduling jitter to the audio path.
            .with_intra_threads(1)
            .map_err(|why| refused(&why))?
            .with_inter_threads(1)
            .map_err(|why| refused(&why))?
            .commit_from_file(model)
            .map_err(|why| refused(&why))?;

        tracing::info!(model = %model.display(), "voice detection loaded");
        Ok(Self {
            session,
            state: vec![0.0; STATE[0] * STATE[1] * STATE[2]],
            context: vec![0.0; CONTEXT],
        })
    }

    /// Forget what has just been heard.
    ///
    /// Called when listening stops and starts again. The recurrent state is
    /// about a moment that has passed, and carrying it across a gap makes the
    /// first window of the next one worse.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// How likely this window is to be speech.
    ///
    /// # Errors
    ///
    /// [`VadFault::WrongWindow`] when the window is not [`WINDOW`] samples —
    /// which the model itself would not report — or [`VadFault::Failed`] when
    /// inference fails.
    pub fn hear(&mut self, window: &[f32]) -> Result<Probability, VadFault> {
        if window.len() != WINDOW {
            return Err(VadFault::WrongWindow {
                given: window.len(),
            });
        }
        let failed = |why: ort::Error| VadFault::Failed(why.to_string());

        let mut audio = Vec::with_capacity(CONTEXT.saturating_add(WINDOW));
        audio.extend_from_slice(&self.context);
        audio.extend_from_slice(window);

        let samples =
            Tensor::from_array(([1_usize, audio.len()], audio)).map_err(failed)?;
        let state = Tensor::from_array((STATE, self.state.clone())).map_err(failed)?;
        let rate = Tensor::from_array((
            [1_usize],
            vec![i64::from(SampleRate::recognition().into_inner())],
        ))
        .map_err(failed)?;

        let outputs = self
            .session
            .run(ort::inputs!["input" => samples, "state" => state, "sr" => rate])
            .map_err(failed)?;

        // The new state has to be kept, or every window is judged as if it were
        // the first — which is the same silent failure as the missing context.
        if let Some(next) = outputs.get("stateN") {
            let (_shape, values) = next.try_extract_tensor::<f32>().map_err(failed)?;
            self.state.clear();
            self.state.extend_from_slice(values);
        }

        let Some(said) = outputs.get("output") else {
            return Err(VadFault::Failed("the model produced no output".to_owned()));
        };
        let (_shape, scores) = said.try_extract_tensor::<f32>().map_err(failed)?;
        let score = scores.first().copied().unwrap_or(0.0);

        // Keep the tail for the next window, before the borrow ends.
        self.context.clear();
        self.context
            .extend_from_slice(window.get(WINDOW.saturating_sub(CONTEXT)..).unwrap_or(&[]));

        // A score outside `0..=1` means the model was fed something it did not
        // understand. Clamping would hide it; reporting it as certain silence
        // would too. It is a fault.
        Probability::try_new(score).map_err(|_ignored| {
            VadFault::Failed(format!(
                "the model returned {score}, which is not a probability"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The message has to name the number, because the model will not. A window
    /// of the wrong size is answered with near-zero probabilities and the app
    /// goes deaf with nothing reported.
    #[test]
    fn the_wrong_window_size_names_both_numbers() {
        let fault = VadFault::WrongWindow { given: 480 };
        let said = fault.to_string();
        assert!(said.contains("512"), "{said}");
        assert!(said.contains("480"), "{said}");
    }

    #[test]
    fn a_model_that_will_not_load_names_the_file() {
        let fault = VadFault::WillNotLoad {
            path: "silero_vad.onnx".to_owned(),
            why: "not a protobuf".to_owned(),
        };
        assert!(fault.to_string().contains("silero_vad.onnx"), "{fault}");
    }

    /// The two constants the model does not report being given wrong.
    #[test]
    fn the_window_and_context_are_the_ones_silero_v5_mandates() {
        assert_eq!(
            WINDOW, 512,
            "any other size returns near-zero for real speech"
        );
        assert_eq!(CONTEXT, 64, "0.93 with it, 0.003 without");
    }
}
