//! The encoder is given the audio plus two seconds of silence, not thirty
//! seconds — this is the re-check that the words survive it and the cost
//! falls.
//!
//! Run by hand, like `streaming_cost.rs`:
//!
//! ```text
//! V2T_MODEL=<a converted whisper directory> \
//! V2T_SPEECH=<a wav of speech, 20 s or more> \
//! cargo test -p voice2tts-models --test short_input -- --ignored --nocapture
//! ```
//!
//! # What it checks
//!
//! Fed audio with no silence after it, Whisper's decoder does not stop: it
//! repeats the last word until the length cap. That is the failure a too-short
//! tail produces, and it is what this asserts against — any three-word run
//! appearing three times is a runaway, and the test fails. It prints the cost
//! of each pass beside the verdict, because the cost is the reason the tail is
//! as short as it is.

// A measurement with one assertion. `println!` IS its output -- it is run by
// hand from a terminal and read there -- and `expect` is how it reports that
// the model or the recording it was pointed at is not there.
#![expect(
    clippy::disallowed_macros,
    clippy::expect_used,
    reason = "a hand-run measurement whose whole output is stdout"
)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use voice2tts_core::language::{Heard, Language};
use voice2tts_core::modes::{ComputeType, WhisperTask};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::{BeamSize, Threads};
use voice2tts_models::runtime::Device;
use voice2tts_models::whisper::Driver;

/// Whether any three-word run appears three or more times: the shape of a
/// decoder that never found end-of-text.
fn runs_away(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut seen: HashMap<String, usize> = HashMap::new();
    for run in words.windows(3) {
        *seen.entry(run.join(" ")).or_insert(0) += 1;
    }
    seen.values().any(|count| *count >= 3)
}

#[test]
#[ignore = "a measurement; needs a model and a recording"]
fn a_short_tail_keeps_the_words_and_loses_the_cost() {
    let Ok(model) = std::env::var("V2T_MODEL") else {
        println!("set V2T_MODEL to a converted Whisper directory");
        return;
    };
    let Ok(speech) = std::env::var("V2T_SPEECH") else {
        println!("set V2T_SPEECH to a WAV of speech");
        return;
    };
    let audio =
        voice2tts_audio::wav::read(&PathBuf::from(&speech)).expect("a readable WAV");
    let at_rate =
        voice2tts_audio::resample::to(&audio, SampleRate::recognition()).expect("16 kHz");
    // The driver, not the recogniser: `Recogniser::hear` cuts a runaway to
    // one copy before anybody sees it (`voice2tts_core::runaway`), which is
    // right for the app and wrong for a measurement of whether the decoder
    // ran away in the first place.
    let driver = Driver::load(
        &PathBuf::from(&model),
        Device::Cpu,
        ComputeType::Auto,
        Threads::Automatic,
    )
    .expect("a converted model");

    let per_second =
        usize::try_from(SampleRate::recognition().into_inner()).unwrap_or(16_000);
    let beam = BeamSize::try_new(1).expect("greedy is legal");
    let language = Heard::new(Language::English);
    println!();
    println!("model {model}: audio plus two seconds of silence, beam 1, processor");

    let mut ran_away = Vec::new();
    for seconds in [3_usize, 5, 7, 10, 15, 20] {
        let wanted = seconds.saturating_mul(per_second);
        if at_rate.samples().len() < wanted {
            break;
        }
        let slice = at_rate.samples().get(..wanted).unwrap_or(&[]).to_vec();
        let buffer = Pcm::new(slice, SampleRate::recognition());
        let _warm = driver.run(
            buffer.samples(),
            language,
            WhisperTask::Transcribe,
            beam,
            None,
        );
        let started = Instant::now();
        let text = driver
            .run(
                buffer.samples(),
                language,
                WhisperTask::Transcribe,
                beam,
                None,
            )
            .expect("the model runs");
        let took = started.elapsed();
        let verdict = if runs_away(&text) {
            ran_away.push(seconds);
            "RUNAWAY"
        } else {
            "ok"
        };
        println!(
            "{seconds:>3} s: {:>5} ms  {:>3} words  {verdict}",
            took.as_millis(),
            text.split_whitespace().count()
        );
    }
    assert!(
        ran_away.is_empty(),
        "the decoder ran away at {ran_away:?} s -- the tail is too short"
    );
}
