//! How much it costs to re-read a growing buffer, measured on this machine.
//!
//! Not a test of behaviour — nothing here asserts. It is the measurement M5
//! rests on, kept as code so it can be re-run rather than as a number in a
//! document that nobody can check.
//!
//! ```text
//! V2T_MODEL=<a converted whisper directory> \
//! V2T_SPEECH=<a wav of speech, 30 s or more> \
//! cargo test -p voice2tts-models --test streaming_cost -- --ignored --nocapture
//! ```
//!
//! # What the numbers mean
//!
//! Streaming re-reads the whole buffer every interval, so the cost of a pass
//! grows with how much has been said. Past the point where a pass takes longer
//! than the interval, the buffer grows faster than it can be read and the lag
//! comes back worse than it started — which is why
//! [`voice2tts_core::streaming`] trims, and why the trim point is derived from
//! a *measured* cost rather than a constant.

// A measurement, not a library. `println!` IS its output -- it is run by hand
// from a terminal and read there -- and `expect` is how it reports that the
// model or the recording it was pointed at is not there. Both are banned in
// the app for good reasons that do not apply to a thing nobody ships.
#![expect(
    clippy::disallowed_macros,
    clippy::expect_used,
    clippy::panic,
    reason = "a hand-run measurement whose whole output is stdout"
)]

use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use voice2tts_core::language::{Heard, Language};
use voice2tts_core::modes::{ComputeType, WhisperTask};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::{BeamSize, ThreadCount, Threads};
use voice2tts_models::recognise::Recogniser;

#[test]
#[ignore = "a measurement, not a test; needs a model and a recording"]
fn cost_grows_with_buffer_length() {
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
    // Defaulting to `Auto` rather than to a spelling: `Auto` is what the app
    // uses, so the unset case measures the shipped behaviour.
    let compute = std::env::var("V2T_COMPUTE").map_or(ComputeType::Auto, |asked| {
        ComputeType::parse(&asked)
            .expect("one of auto, int8, int8_float16, float16, float32")
    });
    // The thread count is part of what is being measured, so it is read here
    // rather than left to the automatic answer -- see `V2T_THREADS` above.
    let threads = std::env::var("V2T_THREADS")
        .ok()
        .map_or(Threads::Automatic, |asked| {
            let count = asked.parse::<u16>().expect("a number of threads");
            Threads::Exactly(ThreadCount::try_new(count).expect("1 to 256"))
        });
    // The processor unless asked otherwise, because that is what every machine
    // has. `V2T_DEVICE=cuda` is what answers "is the GPU worth it", and the
    // answer has to be measured on the same recording as the CPU one or it is
    // not a comparison.
    let device = match std::env::var("V2T_DEVICE").as_deref() {
        Ok("cuda") => voice2tts_models::runtime::Device::Cuda,
        Ok("cpu") | Err(_) => voice2tts_models::runtime::Device::Cpu,
        Ok(other) => panic!("V2T_DEVICE is cpu or cuda, not {other:?}"),
    };
    let recogniser = Recogniser::load(&PathBuf::from(&model), device, compute, threads)
        .expect("a converted model");

    let per_second =
        usize::try_from(SampleRate::recognition().into_inner()).unwrap_or(16_000);
    println!();
    println!(
        "model {model}, {} s of speech, beam 1, {}, compute {}, threads {}, {} available",
        at_rate.duration().as_secs(),
        if matches!(device, voice2tts_models::runtime::Device::Cuda) {
            "CUDA"
        } else {
            "CPU"
        },
        compute.as_str(),
        voice2tts_models::threads::resolve(threads),
        std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
    );
    println!(
        "{:>8} {:>10} {:>10} {:>12}",
        "buffer", "first", "pass", "per second"
    );
    let _heading = std::io::stdout().flush();

    for seconds in [2_usize, 5, 10, 15, 20, 30] {
        let wanted = seconds.saturating_mul(per_second);
        if at_rate.samples().len() < wanted {
            break;
        }
        let slice = at_rate.samples().get(..wanted).unwrap_or(&[]).to_vec();
        let buffer = Pcm::new(slice, SampleRate::recognition());

        // Twice, and the second is the one reported: the first pass on a model
        // pays for whatever the allocator and the caches have not warmed yet,
        // and reporting it would flatter every later number by comparison.
        let beam = BeamSize::try_new(1).expect("greedy is legal");
        let language = Heard::new(Language::English);
        let warming = Instant::now();
        let _warm = recogniser.hear(&buffer, language, WhisperTask::Transcribe, beam);
        let cold = warming.elapsed();

        let started = Instant::now();
        let _heard = recogniser.hear(&buffer, language, WhisperTask::Transcribe, beam);
        let took = started.elapsed();

        println!(
            "{seconds:>6} s {:>8} ms {:>8} ms {:>10} ms",
            cold.as_millis(),
            took.as_millis(),
            took.as_millis() / u128::try_from(seconds).unwrap_or(1)
        );
        // Flushed line by line. Piped rather than attached to a terminal,
        // Rust buffers stdout in blocks, so a run that is still working looks
        // exactly like one that has hung -- and this one takes minutes.
        let _flushed = std::io::stdout().flush();
    }
    println!();
}
