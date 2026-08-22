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
use crate::events::{Commentary, Doing, Event, Source};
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
    let Ears {
        mut heard,
        mut detector,
        model,
    } = ears;
    let language = what.recognising.language;
    let mut segmenter = Segmenter::new(what.listening.rules, SampleRate::recognition());
    let mut converting = resample::Stream::new(heard.rate(), SampleRate::recognition())
        .map_err(ListenFault::Resample)?;
    let mut reading = Reading::new(what);
    let mut was_speaking = false;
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
                release(&mut reading.progressive, language, tell, out);
                let _pending = segmenter.suspend();
                detector.reset();
                reading.clear();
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
        reading.pending.extend_from_slice(
            &converting
                .feed(arrived.samples())
                .map_err(ListenFault::Resample)?,
        );

        let mut ended = accumulate(
            &mut reading.pending,
            &mut |window| detector.hear(window).map_err(ListenFault::Detector),
            &mut segmenter,
            &mut reading.buffer,
            &mut reading.pauses,
        )?;

        // The buffer grew past what can be re-read in time. Cut at the most
        // recent pause when there is one: everything before it is finished
        // as its own stretch and everything after it carries on, so no word
        // is split. With no pause to cut at -- a monologue without a breath
        // -- the stretch ends where it stands, which is honest, and is what
        // 0.7's trimming amounted to anyway.
        if !ended && reading.outgrown() {
            match reading.cut_at_the_pause(&model, what, tell, out)? {
                Outgrown::Cut(Handed::NobodyLeft) => return Ok(()),
                Outgrown::Cut(Handed::On) => continue,
                Outgrown::NoPause => ended = true,
            }
        }

        if reading.read_if_due(ended, &model, what, tell, out)? == Handed::NobodyLeft {
            return Ok(());
        }

        if ended {
            release(&mut reading.progressive, language, tell, out);
            reading.clear();
            listening_again(tell);
        }
    }

    release(&mut reading.progressive, language, tell, out);
    Ok(())
}

/// The audio of the stretch in hand and the bookkeeping around it.
///
/// One value rather than six locals, so the loop above stays short enough to
/// read and the two things that consume a buffer — a due pass and a cut at a
/// pause — are methods beside the state they work on.
struct Reading {
    /// Resampled audio not yet fed to the detector in whole windows.
    pending: Vec<f32>,
    /// The speech of the stretch in hand, what every pass re-reads.
    buffer: Vec<f32>,
    /// Where the buffer could be cut in silence.
    pauses: voice2tts_core::streaming::Pauses,
    /// What has settled, what has been said, and how fast passes run.
    progressive: voice2tts_core::streaming::Progressive,
    /// When the last pass started, for pacing.
    last_pass: Instant,
    /// Whether the pace has been said this session; it is said once.
    said_the_pace: bool,
}

/// What became of a buffer that outgrew its target.
enum Outgrown {
    /// It was cut at a pause; the head was read and released, and this is
    /// whether anybody was still there to take it.
    Cut(Handed),
    /// It holds no pause to cut at; the caller ends the stretch as it stands.
    NoPause,
}

impl Reading {
    fn new(what: &Overlapping) -> Self {
        Self {
            pending: Vec::with_capacity(WINDOW * 4),
            buffer: Vec::new(),
            // The same threshold as the segmenter, so the two agree about
            // silence.
            pauses: voice2tts_core::streaming::Pauses::new(
                what.listening.rules.threshold(),
                what.pacing.pause_to_cut(),
            ),
            progressive: voice2tts_core::streaming::Progressive::new(what.pacing),
            last_pass: Instant::now(),
            said_the_pace: false,
        }
    }

    /// Forget the audio in hand. The words are the caller's to release first.
    fn clear(&mut self) {
        self.pending.clear();
        self.buffer.clear();
        self.pauses.forget();
    }

    /// Whether the buffer has grown past what can be re-read in time.
    fn outgrown(&self) -> bool {
        self.progressive.should_trim(seconds_of(self.buffer.len()))
    }

    /// Re-read the buffer if a pass is due, or if the stretch has ended.
    ///
    /// Due is decided by the measured pace, not the clock alone — see
    /// [`voice2tts_core::streaming::Progressive::next_pass_in`]. The first
    /// time the pace has had to slow past the floor by half again, it is said
    /// once, with the device and its why.
    fn read_if_due(
        &mut self,
        ended: bool,
        model: &Recogniser,
        what: &Overlapping,
        tell: &Reporter,
        out: &Sender<Said>,
    ) -> Result<Handed, StreamFault> {
        let due = self.last_pass.elapsed() >= self.progressive.next_pass_in();
        if self.buffer.is_empty() || !(due || ended) {
            return Ok(Handed::On);
        }
        self.last_pass = Instant::now();
        let handed = one_pass(
            &self.buffer,
            model,
            &what.recognising,
            &mut self.progressive,
            tell,
            out,
        )?;
        if !self.said_the_pace
            && let Some(pace) = self.progressive.lagging()
        {
            self.said_the_pace = true;
            say_the_pace(pace, &self.progressive, model, what, tell);
        }
        Ok(handed)
    }

    /// Cut the buffer at the most recent pause, finishing the head as a
    /// stretch.
    ///
    /// Everything before the pause is read once and released; everything
    /// after it stays as the new buffer, so the cut falls in silence and no
    /// word is split. `NoPause` when none is known — a monologue without a
    /// breath — and the caller ends the stretch where it stands, as the first
    /// version always did.
    fn cut_at_the_pause(
        &mut self,
        model: &Recogniser,
        what: &Overlapping,
        tell: &Reporter,
        out: &Sender<Said>,
    ) -> Result<Outgrown, StreamFault> {
        let held = seconds_of(self.buffer.len());
        let Some(at) = self
            .pauses
            .cut_at()
            .filter(|at| *at > 0 && *at < self.buffer.len())
        else {
            tracing::info!(
                seconds = held.as_secs_f32(),
                "the buffer outgrew what can be re-read and holds no pause; ending this stretch"
            );
            return Ok(Outgrown::NoPause);
        };
        tracing::info!(
            seconds = held.as_secs_f32(),
            cut_at = seconds_of(at).as_secs_f32(),
            "the buffer outgrew what can be re-read; cutting at the last pause"
        );
        let before_the_pause: Vec<f32> = self.buffer.drain(..at).collect();
        self.pauses.forget();
        self.last_pass = Instant::now();
        let handed = one_pass(
            &before_the_pause,
            model,
            &what.recognising,
            &mut self.progressive,
            tell,
            out,
        )?;
        if handed == Handed::On {
            release(&mut self.progressive, what.recognising.language, tell, out);
        }
        Ok(Outgrown::Cut(handed))
    }
}

/// Say once, in a line, what pace streaming is managing and on what device.
///
/// Said out loud rather than either stopping or quietly carrying on. The
/// device and its why are the useful half: on a machine with a card,
/// "processor (this build was compiled without CUDA)" is the whole answer.
fn say_the_pace(
    pace: Duration,
    progressive: &voice2tts_core::streaming::Progressive,
    model: &Recogniser,
    what: &Overlapping,
    tell: &Reporter,
) {
    tell.say(Event::Advises {
        about: Commentary::StreamingPace,
        advice: Advice::note(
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
        ),
    });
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
///
/// Said as [`Event::Recognised`] first, exactly as a pass says its words,
/// because the history pairs what was heard with what was composed by that
/// event: the tail of every stretch — which, translated, is every phrase
/// whose heard line went missing — used to be handed on without it.
fn release(
    progressive: &mut voice2tts_core::streaming::Progressive,
    language: Heard,
    tell: &Reporter,
    out: &Sender<Said>,
) {
    let last = progressive.finish();
    if last.trim().is_empty() {
        return;
    }
    tracing::debug!(text = %last, "releasing what was held back");
    tell.say(Event::Recognised {
        text: last.clone(),
        language,
    });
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
/// `pauses` watches the same windows, so the caller knows where the buffer
/// can be cut in silence — see [`voice2tts_core::streaming::Pauses`]. An
/// utterance ending clears it: its offsets were into a buffer that is about
/// to be cleared.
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
    pauses: &mut voice2tts_core::streaming::Pauses,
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
            pauses.saw(speech, buffer.len());
        } else if was {
            buffer.extend_from_slice(&window);
            pauses.saw(speech, buffer.len());
        }
        if finished.is_some() {
            ended = true;
            pauses.forget();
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

    /// Two quiet windows make a pause worth cutting at.
    fn pauses() -> voice2tts_core::streaming::Pauses {
        voice2tts_core::streaming::Pauses::new(
            probability(0.5),
            voice2tts_core::endpoint::WINDOW_TIME * 2,
        )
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

        let mut watching = pauses();
        let ended = accumulate(
            &mut pending,
            &mut hear,
            &mut segmenter,
            &mut buffer,
            &mut watching,
        )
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
        let _still = accumulate(
            &mut pending,
            &mut hear,
            &mut segmenter,
            &mut buffer,
            &mut watching,
        )
        .expect("no fault");
        assert_eq!(buffer.len(), WINDOW * 5);
    }

    /// A breath inside an utterance -- quiet too short to end it -- is where
    /// the buffer may be cut: the offset is the end of that quiet, in the
    /// buffer's own samples, and speech resuming leaves it where it was.
    #[test]
    fn a_pause_inside_the_utterance_marks_where_to_cut() {
        let mut segmenter = Segmenter::new(rules(), SampleRate::recognition());
        let mut buffer: Vec<f32> = Vec::new();
        let mut watching = pauses();

        // Two loud windows trigger (the onset is those two); three quiet
        // windows are a pause but not an ending; one loud window resumes.
        let mut pending: Vec<f32> = Vec::new();
        pending.extend(std::iter::repeat_n(1.0_f32, WINDOW * 6));
        let script = [0.9_f32, 0.9, 0.0, 0.0, 0.0, 0.9];
        let mut turn = 0_usize;
        let mut hear = move |_window: &[f32]| {
            let answer = script.get(turn).copied().unwrap_or(0.9);
            turn += 1;
            Ok(probability(answer))
        };
        let ended = accumulate(
            &mut pending,
            &mut hear,
            &mut segmenter,
            &mut buffer,
            &mut watching,
        )
        .expect("no fault");
        assert!(!ended, "a breath is not an ending");
        assert_eq!(buffer.len(), WINDOW * 6);
        assert_eq!(
            watching.cut_at(),
            Some(WINDOW * 5),
            "the end of the quiet, before speech resumed"
        );
    }

    /// The tail of a stretch reaches the history with its heard line: release
    /// says `Recognised` before it hands the words on, exactly as a pass does.
    /// Without it the last phrase of every utterance -- and, translated,
    /// every phrase whose heard text went missing -- arrived with nothing to
    /// pair with.
    #[test]
    fn releasing_says_what_was_heard_before_handing_it_on() {
        use voice2tts_core::language::Language;
        use voice2tts_core::streaming::{Progressive, Streaming};

        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let (out, handed) = crate::link::link::<Said>();
        let mut progressive = Progressive::new(Streaming::default());
        let _first = progressive.push(
            "the last words",
            Duration::from_millis(50),
            Duration::from_secs(3),
        );
        release(&mut progressive, Heard::new(Language::English), &tell, &out);
        let said = news.take_ready();
        assert!(
            matches!(
                said.as_slice(),
                [Event::Recognised { text, language: _ }] if text == "the last words"
            ),
            "{said:?}"
        );
        assert!(handed.next().is_some(), "the words were not handed on");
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
        let mut watching = pauses();
        let ended = accumulate(
            &mut pending,
            &mut hear,
            &mut segmenter,
            &mut buffer,
            &mut watching,
        )
        .expect("no fault");
        assert!(!ended);
        assert!(buffer.is_empty(), "a quiet room filled the buffer");
    }
}
