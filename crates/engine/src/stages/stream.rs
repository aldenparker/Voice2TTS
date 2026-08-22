//! The streaming stage: listening and recognising in one loop.

use std::time::{Duration, Instant};

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Devices, Direction};
use voice2tts_audio::resample;
use voice2tts_core::endpoint::{Segmenter, WINDOW};
use voice2tts_core::language::Heard;
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_models::recognise::Recogniser;
use voice2tts_models::vad::Silero;

use super::listen::{ListenFault, Listening};
use super::recognise::Recognising;
use super::{LISTEN_TICK, Reporter, Said, Shared, keep_going};
use crate::events::{Doing, Event, Source};
use crate::link::{Handed, Sender};

/// Everything the streaming stage needs to rebuild itself.
///
/// It owns the microphone, the detector **and** the recogniser, which is one
/// more resource than any other stage. That is not the pattern breaking down —
/// it is the work: streaming is a tight loop between a growing buffer and the
/// model reading it, and a channel between the two would carry the same audio
/// back and forth twice a second for nothing.
#[derive(Debug, Clone, bon::Builder)]
#[non_exhaustive]
pub struct Overlapping {
    /// The microphone, the detector and the endpointing rules.
    listening: Listening,
    /// The model and what it is asked for.
    recognising: Recognising,
    /// How often to re-read, and how much to keep.
    pacing: voice2tts_core::streaming::Streaming,
}

/// Why streaming stopped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StreamFault {
    /// The microphone, the detector, or the audio path.
    #[error(transparent)]
    Listen(#[from] ListenFault),
    /// The recogniser would not load, or failed.
    #[error(transparent)]
    Recognise(#[from] voice2tts_models::recognise::RecogniseFault),
}

/// The three resources the streaming stage owns.
///
/// One struct rather than three arguments: they are built together, they fail
/// together, and they are rebuilt together.
struct Ears {
    heard: Capture,
    detector: Silero,
    model: Recogniser,
}

/// Listen and recognise at the same time, releasing words as they settle.
///
/// The other recognition mode. Where [`super::listen()`] hands a finished
/// utterance to [`super::recognise()`], this re-reads a growing buffer every
/// half second and releases whatever two consecutive passes agree on — see
/// [`voice2tts_core::streaming`], where the rule and all its tests live.
///
/// # It gives up rather than falling behind
///
/// A machine that cannot read the buffer inside the interval falls further
/// behind on every phrase, until the mode is worse than the one it replaced.
/// After three over-budget passes this stage says so and finishes, and the
/// interface's job is to offer sentence mode.
pub fn stream(what: &Overlapping, shared: &Shared, tell: &Reporter, out: &Sender<Said>) {
    keep_going(
        "stream",
        shared,
        tell,
        || {
            let devices = Devices::list(Direction::Input).map_err(ListenFault::from)?;
            let chosen = devices
                .resolve(&what.listening.device)
                .map_err(ListenFault::from)?;
            let heard = Capture::open(chosen).map_err(ListenFault::from)?;
            let detector = Silero::load(&what.listening.detector, what.listening.runtime)
                .map_err(ListenFault::from)?;
            let model = Recogniser::load(
                &what.recognising.model,
                what.recognising.device,
                what.recognising.compute,
                what.recognising.threads,
            )?;
            Ok::<_, StreamFault>(Ears {
                heard,
                detector,
                model,
            })
        },
        |ears| streaming_loop(what, shared, tell, out, ears),
    );
}

/// The streaming loop, once its resources are built.
///
/// Split out of [`stream`] because a loop with a model, a detector, a buffer
/// and a deadline in it is long enough to hide something, and this codebase's
/// whole argument is that hidden things are the bugs.
fn streaming_loop(
    what: &Overlapping,
    shared: &Shared,
    tell: &Reporter,
    out: &Sender<Said>,
    ears: Ears,
) -> Result<(), StreamFault> {
    use voice2tts_core::streaming::Progressive;

    let Ears {
        mut heard,
        mut detector,
        model,
    } = ears;
    let language = what.recognising.language;
    let mut segmenter = Segmenter::new(what.listening.rules, SampleRate::recognition());
    let mut converting = resample::Stream::new(heard.rate(), SampleRate::recognition())
        .map_err(ListenFault::Resample)?;
    let mut pending: Vec<f32> = Vec::with_capacity(WINDOW * 4);
    let mut buffer: Vec<f32> = Vec::new();
    let mut progressive = Progressive::new(what.pacing);
    let mut last_pass = Instant::now();
    let mut was_speaking = false;
    tell.say(Event::Now(Doing::Listening));

    while !shared.stopping() {
        if let Some(why) = heard.stopped() {
            return Err(StreamFault::Listen(ListenFault::Capture(why)));
        }

        // Half duplex, exactly as in sentence mode: while the app is speaking,
        // those windows are its own voice coming back.
        if shared.is_speaking() {
            if !was_speaking {
                was_speaking = true;
                release(&mut progressive, language, out);
                let _pending = segmenter.suspend();
                detector.reset();
                pending.clear();
                buffer.clear();
            }
            let _discarded = heard.take();
            std::thread::sleep(LISTEN_TICK);
            continue;
        }
        was_speaking = false;

        let arrived = heard.take();
        if arrived.is_empty() {
            std::thread::sleep(LISTEN_TICK);
            continue;
        }
        pending.extend_from_slice(
            &converting
                .feed(arrived.samples())
                .map_err(ListenFault::Resample)?,
        );

        let mut ended =
            accumulate(&mut pending, &mut detector, &mut segmenter, &mut buffer)?;

        // The buffer grew past what can be re-read in time. Rather than cutting
        // into audio whose words may not have been spoken -- which is how a
        // word gets said twice -- the stretch is ended here and a new one
        // started. A monologue with no pause in it comes out in pieces, which
        // is honest, and is what 0.7's trimming amounted to anyway.
        let held = seconds_of(buffer.len());
        if !ended && progressive.should_trim(held) {
            tracing::info!(
                seconds = held.as_secs_f32(),
                "the buffer outgrew what can be re-read; ending this stretch"
            );
            ended = true;
        }

        let due = last_pass.elapsed() >= what.pacing.interval();
        if buffer.is_empty() || !(due || ended) {
            continue;
        }

        last_pass = Instant::now();
        let handed = one_pass(
            &buffer,
            &model,
            &what.recognising,
            &mut progressive,
            tell,
            out,
        )?;
        if handed == Handed::NobodyLeft {
            return Ok(());
        }

        if progressive.is_behind() {
            // Said out loud rather than quietly carrying on. An app chosen for
            // its low latency that silently has none is worse than one that
            // admits it cannot manage.
            tell.say(Event::Stopped {
                stage: "stream",
                why: format!(
                    "this machine cannot re-read the buffer in {} ms, so streaming falls \
                     further behind on every phrase. Choose sentence recognition, or a \
                     smaller model.",
                    what.pacing.interval().as_millis()
                ),
            });
            return Ok(());
        }

        if ended {
            release(&mut progressive, language, out);
            buffer.clear();
            tell.say(Event::Now(Doing::Listening));
        }
    }

    release(&mut progressive, language, out);
    Ok(())
}

fn seconds_of(samples: usize) -> Duration {
    let rate = u64::from(SampleRate::recognition().into_inner());
    Duration::from_millis(
        u64::try_from(samples).unwrap_or(0).saturating_mul(1000) / rate.max(1),
    )
}

/// Hand over whatever a session was holding back.
///
/// The last words of an utterance are the ones most likely to be waiting for a
/// full stop that never comes, so they are the ones that go missing without
/// this. `finish` also forgets the utterance, so the callers that reach here
/// without a fresh pass first (half duplex, loop exit) drop audio that
/// arrived after the last pass — the same as before the reset moved inside,
/// and the price of never speaking a word twice.
fn release(
    progressive: &mut voice2tts_core::streaming::Progressive,
    language: Heard,
    out: &Sender<Said>,
) {
    let last = progressive.finish();
    if last.trim().is_empty() {
        return;
    }
    tracing::debug!(text = %last, "releasing what was held back");
    let _handed = out.hand_on(Said::new(last, language, Source::Microphone));
}

/// Feed whole windows to the detector and keep the audio that is speech.
///
/// Returns whether an utterance ended in this batch. Split out of [`stream`]
/// because the loop it lives in is already long enough to hide something.
fn accumulate(
    pending: &mut Vec<f32>,
    detector: &mut Silero,
    segmenter: &mut Segmenter,
    buffer: &mut Vec<f32>,
) -> Result<bool, StreamFault> {
    let mut ended = false;
    while pending.len() >= WINDOW {
        let window: Vec<f32> = pending.drain(..WINDOW).collect();
        let speech = detector.hear(&window).map_err(ListenFault::Detector)?;
        // Kept when speech was in progress OR has just started: the segmenter
        // holds a pre-roll, and the window that triggers it is already speech.
        let was = segmenter.is_speaking();
        let finished = segmenter.push(&window, speech);
        if was || segmenter.is_speaking() {
            buffer.extend_from_slice(&window);
        }
        if finished.is_some() {
            ended = true;
        }
    }
    Ok(ended)
}

/// Re-read the buffer once and hand on whatever has settled.
///
/// The timing goes back into the measurement that decides how much audio can
/// be kept: a slow model has to keep a shorter buffer, and that is measured
/// rather than assumed because it varies fourfold between model sizes.
fn one_pass(
    buffer: &[f32],
    model: &Recogniser,
    what: &Recognising,
    progressive: &mut voice2tts_core::streaming::Progressive,
    tell: &Reporter,
    out: &Sender<Said>,
) -> Result<Handed, StreamFault> {
    let audio = Pcm::new(buffer.to_vec(), SampleRate::recognition());
    let started = Instant::now();
    let said = model.hear(&audio, what.language, what.task, what.beam)?;
    let took = started.elapsed();

    let passed = progressive.push(said.words().unwrap_or(""), took, audio.duration());
    if !passed.has_speech() {
        return Ok(Handed::On);
    }

    tell.say(Event::Recognised {
        text: passed.speakable().to_owned(),
        language: what.language,
    });
    Ok(out.hand_on(Said::new(
        passed.speakable().to_owned(),
        what.language,
        Source::Microphone,
    )))
}
