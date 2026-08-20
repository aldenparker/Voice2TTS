//! Does `ort` load Silero and return speech probabilities?
//!
//! The same `silero_vad.onnx` 0.7 shipped, so a wrong answer here means the
//! runtime, not the model.
//!
//! The check feeds silence and then a tone. It does not assert the tone reads
//! as speech -- a sine wave is not speech and Silero is right to say so -- only
//! that the model loads, accepts the shapes, and carries its state forward. 0.7
//! learned that Silero without its context window returns near-zero for even
//! loud speech, which is exactly the kind of quiet wrongness a "did it load"
//! check misses.
//!
//! Note for the port: tensors are built from `(shape, Vec<T>)` rather than from
//! `ndarray`. ort pulls ndarray 0.17 and this would otherwise have to track it
//! exactly -- two versions in one graph are two different types, and the error
//! says "trait not satisfied" rather than "you have two ndarrays".

use ort::session::Session;
use ort::value::Tensor;

use crate::{Outcome, paths};

const SAMPLE_RATE: i64 = 16_000;
const WINDOW: usize = 512;
const STATE: [usize; 3] = [2, 1, 128];

pub fn check() -> Outcome {
    let Some(root) = paths::bundled() else {
        return Outcome::Skip("no models directory; set V2T_SPIKE_MODELS".into());
    };
    let model = root.join("vad").join("silero_vad.onnx");
    if !model.is_file() {
        return Outcome::Skip(format!("{} is not there", model.display()));
    }

    // `load-dynamic` means ort does NOT link ONNX Runtime -- it opens the
    // library at runtime, and `download-binaries` does not supply one. With
    // nothing to open, the first call HANGS rather than failing, which cost
    // twenty minutes of watching a process use no CPU. Check first and say so.
    match std::env::var_os("ORT_DYLIB_PATH") {
        Some(path) if std::path::Path::new(&path).is_file() => {}
        Some(path) => {
            return Outcome::Fail(format!(
                "ORT_DYLIB_PATH points at {}, which is not there",
                std::path::Path::new(&path).display()
            ));
        }
        None => {
            return Outcome::Skip(
                "ORT_DYLIB_PATH is unset. ort is built with `load-dynamic`, so it \
                 opens onnxruntime at runtime and needs to be told where -- \
                 without it the first call hangs silently."
                    .into(),
            );
        }
    }

    let mut session = match Session::builder().and_then(|mut b| b.commit_from_file(&model)) {
        Ok(s) => s,
        Err(e) => return Outcome::Fail(format!("ort will not load the model: {e}")),
    };

    let mut state = vec![0.0_f32; STATE[0] * STATE[1] * STATE[2]];
    let mut readings: Vec<(&str, f32)> = Vec::new();

    for (label, samples) in [("silence", silence()), ("tone", tone())] {
        for chunk in samples.chunks(WINDOW) {
            if chunk.len() < WINDOW {
                break;
            }

            let input = match Tensor::from_array((vec![1_usize, WINDOW], chunk.to_vec())) {
                Ok(t) => t,
                Err(e) => return Outcome::Fail(format!("bad audio tensor: {e}")),
            };
            let state_in = match Tensor::from_array((STATE.to_vec(), state.clone())) {
                Ok(t) => t,
                Err(e) => return Outcome::Fail(format!("bad state tensor: {e}")),
            };
            let rate = match Tensor::from_array((vec![1_usize], vec![SAMPLE_RATE])) {
                Ok(t) => t,
                Err(e) => return Outcome::Fail(format!("bad sample-rate tensor: {e}")),
            };

            let outputs =
                match session.run(ort::inputs!["input" => input, "state" => state_in, "sr" => rate])
                {
                    Ok(o) => o,
                    Err(e) => return Outcome::Fail(format!("inference failed: {e}")),
                };

            let Ok((_, probability)) = outputs["output"].try_extract_tensor::<f32>() else {
                return Outcome::Fail("no 'output' tensor in the result".into());
            };
            let Ok((_, next)) = outputs["stateN"].try_extract_tensor::<f32>() else {
                return Outcome::Fail("no 'stateN' -- the model is supposed to carry context".into());
            };

            let Some(&p) = probability.first() else {
                return Outcome::Fail("'output' was empty".into());
            };
            if !p.is_finite() {
                return Outcome::Fail(format!("{label} produced a non-finite probability"));
            }
            state = next.to_vec();
            readings.push((label, p));
        }
    }

    if readings.is_empty() {
        return Outcome::Fail("no windows were processed".into());
    }
    let carried = state.iter().any(|v| *v != 0.0);

    Outcome::Pass(format!(
        "{} windows; silence {:.3}, tone {:.3}; state carried: {carried}",
        readings.len(),
        mean(&readings, "silence"),
        mean(&readings, "tone"),
    ))
}

fn mean(all: &[(&str, f32)], want: &str) -> f32 {
    let picked: Vec<f32> = all.iter().filter(|(l, _)| *l == want).map(|(_, p)| *p).collect();
    if picked.is_empty() {
        0.0
    } else {
        picked.iter().sum::<f32>() / picked.len() as f32
    }
}

fn silence() -> Vec<f32> {
    vec![0.0; WINDOW * 8]
}

fn tone() -> Vec<f32> {
    (0..WINDOW * 8)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            (t * 220.0 * std::f32::consts::TAU).sin() * 0.3
        })
        .collect()
}
