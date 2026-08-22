//! The streaming stage: listening and recognising in one loop.

use std::time::{Duration, Instant};

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Devices, Direction};
use voice2tts_audio::resample;
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::endpoint::{Probability, Segmenter, WINDOW};
use voice2tts_core::language::Heard;
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::silence::Watch;
use voice2tts_models::recognise::{Recogniser, Transcript};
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
/// interval and releases whatever two consecutive passes agree on — see
/// [`voice2tts_core::streaming`], where the rule and all its tests live.
///
/// # It paces itself rather than giving up
///
/// Each pass is timed, and the next is due when the measured pace says so
/// ([`voice2tts_core::streaming::Progressive::next_pass_in`]): a machine whose
/// passes take longer re-reads less often, with a bounded buffer and so a
/// bounded lag. The first version stopped after three over-budget passes and
/// told the person to choose sentence mode — a collapse where a degrade was
/// there. Now it says once, in a line, what pace it is managing and on what
/// device, and carries on.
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
    // Said once per session: the pace, and why. A line that repeated every
    // pass would be the dead-microphone warning all over again.
    let mut said_the_pace = false;
    // The same dead-microphone watch `listen` keeps: exact zeros look like a
    // quiet room from in here, and without this the window says "listening"
    // for as long as somebody keeps talking into a dead device.
    let mut watch = Watch::new();
    listening_again(tell);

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
        super::listen::report_the_line(&mut watch, &arrived, heard.device(), tell);
        pending.extend_from_slice(
            &converting
                .feed(arrived.samples())
                .map_err(ListenFault::Resample)?,
        );

        let mut ended = accumulate(
            &mut pending,
            &mut |window| detector.hear(window).map_err(ListenFault::Detector),
            &mut segmenter,
            &mut buffer,
        )?;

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

        let due = last_pass.elapsed() >= progressive.next_pass_in();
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

        if !said_the_pace && let Some(pace) = progressive.lagging() {
            // Said out loud, once, rather than either stopping or quietly
            // carrying on. The device and its why are the useful half: on a
            // machine with a card, "processor (this build was compiled
            // without CUDA)" is the whole answer.
            said_the_pace = true;
            tell.say(Event::Advises(Advice::note(
                format!(
                    "Streaming is re-reading every {:.1} s rather than every {:.1} s: {} takes \
                     about {} ms per pass on the {}. A smaller model re-reads faster.",
                    pace.as_secs_f32(),
                    what.pacing.interval().as_secs_f32(),
                    model.name(),
                    progressive.typical_pass().as_millis(),
                    what.recognising.runs_on,
                ),
                Where::Recognition,
            )));
        }

        if ended {
            release(&mut progressive, language, out);
            buffer.clear();
            listening_again(tell);
        }
    }

    release(&mut progressive, language, out);
    Ok(())
}

/// Report the stage back at rest, listening for the next stretch.
fn listening_again(tell: &Reporter) {
    tell.say(Event::Now {
        stage: "stream",
        doing: Doing::Listening,
    });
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
    // Stamped here: a stretch has no single end, and the words are as
    // fresh as the last pass that settled them.
    let _handed = out.hand_on(Said::new(
        last,
        language,
        Source::Microphone,
        Instant::now(),
    ));
}

/// Feed whole windows to the detector and keep the audio that is speech.
///
/// Returns whether an utterance ended in this batch. Split out of [`stream`]
/// because the loop it lives in is already long enough to hide something —
/// and generic over `hear` rather than taking the [`Silero`] directly, so
/// the tests below can script the detector's answers instead of quietly
/// depending on a downloaded model.
///
/// At the moment the segmenter's trigger fires, the buffer is extended from
/// [`Segmenter::onset`] — everything captured so far, the pre-roll and the
/// trigger run in one piece, current window included. Extending from the
/// bare window instead was the shipped bug: the first quarter-second of
/// every utterance existed only in the [`crate::Utterance`] that arrives
/// after the words had already been read.
///
/// One known edge is left as it is: if utterance A ends and utterance B
/// triggers inside the same batch, the caller's ended-branch `buffer.clear()`
/// wipes B's onset. Fixing that needs per-window events out of this
/// function, and the cost today is one pre-roll in a case that needs two
/// utterances inside sixty-four milliseconds.
fn accumulate<H>(
    pending: &mut Vec<f32>,
    hear: &mut H,
    segmenter: &mut Segmenter,
    buffer: &mut Vec<f32>,
) -> Result<bool, StreamFault>
where
    H: FnMut(&[f32]) -> Result<Probability, ListenFault>,
{
    let mut ended = false;
    while pending.len() >= WINDOW {
        let window: Vec<f32> = pending.drain(..WINDOW).collect();
        let speech = hear(&window)?;
        let was = segmenter.is_speaking();
        let finished = segmenter.push(&window, speech);
        if segmenter.is_speaking() && !was {
            // The trigger. The current window is already inside the onset.
            buffer.extend_from_slice(segmenter.onset());
        } else if was {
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
    // What was already handed on goes in as the prompt, so a new stretch does
    // not start cold -- see `voice2tts_core::streaming`'s module doc.
    let said = model.hear_after(
        progressive.context(),
        &audio,
        what.language,
        what.task,
        what.beam,
    )?;
    let took = started.elapsed();

    // An explicit match, not `words().unwrap_or("")`. A pass that heard
    // nothing must not push an empty hypothesis: `finish` releases the last
    // hypothesis's tail, and one blank pass at the wrong moment would erase
    // exactly the words it exists to save.
    let heard = match said {
        Transcript::Words(text) => text,
        Transcript::TooShort(_) | Transcript::Silence => return Ok(Handed::On),
    };
    let passed = progressive.push(&heard, took, audio.duration());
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
        Instant::now(),
    )))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use voice2tts_core::endpoint::Endpointing;

    use super::*;

    fn probability(value: f32) -> Probability {
        Probability::try_new(value).expect("a legal probability")
    }

    /// Two windows of trigger, two of pre-roll, small enough to feed by hand.
    fn rules() -> Endpointing {
        Endpointing::builder()
            .min_speech(Duration::from_millis(64))
            .preroll(Duration::from_millis(64))
            .build()
    }

    /// The bug this function shipped with: at the trigger, only the current
    /// window reached the buffer, so the first quarter-second of every
    /// utterance was read by the model only after the words had passed.
    #[test]
    fn the_trigger_carries_the_onset_into_the_buffer_exactly_once() {
        let mut segmenter = Segmenter::new(rules(), SampleRate::recognition());
        let mut buffer: Vec<f32> = Vec::new();

        // Two quiet windows marked 2.0 -- a soft onset the detector missed --
        // then two loud windows marked 1.0 that trigger.
        let mut pending: Vec<f32> = Vec::new();
        pending.extend(std::iter::repeat_n(2.0_f32, WINDOW * 2));
        pending.extend(std::iter::repeat_n(1.0_f32, WINDOW * 2));

        let script = [0.0_f32, 0.0, 0.9, 0.9];
        let mut turn = 0_usize;
        let mut hear = move |_window: &[f32]| {
            let answer = script.get(turn).copied().unwrap_or(0.9);
            turn += 1;
            Ok(probability(answer))
        };

        let ended = accumulate(&mut pending, &mut hear, &mut segmenter, &mut buffer)
            .expect("no fault in a scripted detector");
        assert!(!ended, "the utterance is still going");
        assert!(segmenter.is_speaking());

        // Everything captured so far is in the buffer exactly once: the two
        // quiet pre-roll windows and the two loud trigger windows.
        assert_eq!(buffer.len(), WINDOW * 4, "a window was lost or doubled");
        let quiet = buffer
            .iter()
            .filter(|sample| (**sample - 2.0).abs() < f32::EPSILON)
            .count();
        assert_eq!(quiet, WINDOW * 2, "the onset was clipped");

        // And steady state appends one window per window, no re-delivery.
        pending.extend(std::iter::repeat_n(3.0_f32, WINDOW));
        let _still = accumulate(&mut pending, &mut hear, &mut segmenter, &mut buffer)
            .expect("no fault");
        assert_eq!(buffer.len(), WINDOW * 5);
    }

    /// Windows that are not speech never reach the buffer: the model re-reads
    /// the buffer twice a second, and silence in it is pure cost.
    #[test]
    fn silence_before_the_trigger_stays_out_of_the_buffer() {
        let mut segmenter = Segmenter::new(rules(), SampleRate::recognition());
        let mut buffer: Vec<f32> = Vec::new();

        let mut pending: Vec<f32> = Vec::new();
        pending.extend(std::iter::repeat_n(0.5_f32, WINDOW * 8));
        let mut hear = |_window: &[f32]| Ok(probability(0.0));
        let ended = accumulate(&mut pending, &mut hear, &mut segmenter, &mut buffer)
            .expect("no fault");
        assert!(!ended);
        assert!(buffer.is_empty(), "a quiet room filled the buffer");
    }
}
