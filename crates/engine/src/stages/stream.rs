//! The streaming stage: listening and recognising in one loop.
//!
//! # It is a stream, so it never stops listening and never blocks
//!
//! Two things this stage must never do, because each one is audio lost from
//! somebody who is still talking:
//!
//! - **Stop listening while the voice speaks.** Both modes used to mute the
//!   microphone while the app was speaking, because those windows are its own
//!   voice coming back and the utterance that follows would be its own words;
//!   streaming could not afford it — with translation on, the voice is
//!   speaking the previous phrase for most of the time the person is saying
//!   the next one, and a microphone muted for that is a stream with holes in
//!   it — so it kept listening and paid for it, and the cost was stated on
//!   the monitor-volume setting. [`voice2tts_audio::echo`] pays it properly
//!   now: the voice is taken back out of what the microphone hears, in both
//!   modes, and neither one mutes. What is left is the room, so headphones or
//!   a turned-down monitor are still the better arrangement, not the
//!   load-bearing one.
//! - **Block on the composer.** The links between stages are bounded at two
//!   and blocking, and for sentence mode that is right. For a stream it is
//!   not: the voice speaks at talking speed, so somebody who talks for ten
//!   minutes straight hands it ten minutes of speech, and a stage that waits
//!   for the voice to catch up stops reading the microphone — whose ring
//!   then overflows and drops what was said. So this stage keeps an outbox
//!   of its own, hands phrases on only when the composer has room, and says
//!   how far behind the voice is ([`Commentary::StreamingBacklog`]). The
//!   backlog lives in text, which is cheap, rather than in audio, which is
//!   not; and when the session stops, whatever the composer could not take
//!   is said as not said rather than quietly dropped.
//!
//! And if the microphone's ring does overflow — a pass that held this
//! thread for longer than the ring — it is said ([`Commentary::AudioDropped`])
//! rather than found out from a missing word.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Devices, Direction};
use voice2tts_audio::resample;
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::endpoint::{Probability, Segmenter, WINDOW};
use voice2tts_core::language::Heard;
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::silence::Watch;
use voice2tts_core::streaming::Head;
use voice2tts_models::recognise::{Recogniser, Transcript};
use voice2tts_models::vad::Silero;

use super::listen::{Drops, ListenFault, Listening, decide};
use super::recognise::Recognising;
use super::{LISTEN_TICK, Reporter, Said, Shared, keep_going};
use crate::events::{Commentary, Doing, Event, Source, Stage};
use crate::link::{Handed, Offered, Sender};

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

/// How many phrases may wait for the composer before it is worth a line.
///
/// One or two is the voice finishing a sentence. Three is the person talking
/// faster than the voice can speak, and that is worth saying — not to stop
/// anything, but so that a voice twenty seconds behind is not a mystery.
const BACKLOG_WORTH_A_LINE: usize = 3;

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
        Stage::Stream,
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
///
/// There is no half-duplex branch here, on purpose — see the module doc. The
/// microphone is read on every lap, whatever the voice is doing.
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
    // The whole reason this mode can leave the microphone open while the
    // voice speaks. Absent is not a failure -- streaming without it is what
    // shipped before, and it is better than not streaming.
    let mut cancelling = what.listening.echo.clone().and_then(|reference| {
        match voice2tts_audio::echo::Canceller::new(reference) {
            Ok(canceller) => Some(canceller),
            Err(why) => {
                tracing::error!(
                    %why,
                    "echo cancellation could not start; the microphone will \
                     hear the voice"
                );
                None
            }
        }
    });
    let mut reading = Reading::new(what);
    // The same dead-microphone watch `listen` keeps: exact zeros look like a
    // quiet room from in here, and without this the window says "listening"
    // for as long as somebody keeps talking into a dead device.
    let mut watch = Watch::new();
    reading.say_what_it_is_doing(&segmenter, tell);

    // The loop in a closure, for the same reason as `listen`'s: a fault
    // inside it must still reach the hand-over below, or the phrases already
    // announced as recognised vanish with it.
    let mut lap = || -> Result<(), StreamFault> {
        while !shared.stopping() {
            if let Some(why) = heard.stopped() {
                return Err(StreamFault::Listen(ListenFault::Capture(why)));
            }
            // First, every lap: the composer may have room now for what it
            // had no room for a moment ago, whether or not any audio arrived.
            if reading.flush(out, shared, tell) == Handed::NobodyLeft {
                return Ok(());
            }

            let arrived = heard.take();
            reading.drops.report(&heard, tell);
            if arrived.is_empty() {
                std::thread::sleep(LISTEN_TICK);
                continue;
            }
            super::listen::report_the_line(&mut watch, &arrived, heard.device(), tell);
            let mut at_recognition = converting
                .feed(arrived.samples())
                .map_err(ListenFault::Resample)?;
            // Before the detector sees it, not after: the voice's own speech
            // triggering an utterance is the failure this exists to stop.
            if let Some(canceller) = cancelling.as_mut() {
                at_recognition = canceller.cancel(&at_recognition);
            }
            reading.pending.extend_from_slice(&at_recognition);

            // The same one-segmenter rule as sentence mode: a held key is
            // certainly speech, whatever the detector thinks. The first
            // version asked the detector alone, so under `Both` the key
            // changed nothing and nothing said so.
            let held = shared.is_holding();
            let trigger = what.listening.trigger;
            let mut ended = accumulate(
                &mut reading.pending,
                &mut |window| decide(trigger, held, &mut detector, window),
                &mut segmenter,
                &mut reading.buffer,
                &mut reading.pauses,
            )?;
            reading.say_what_it_is_doing(&segmenter, tell);

            // The buffer grew past what can be re-read in time. Cut at the
            // most recent pause when there is one: everything before it is
            // finished as its own stretch and everything after it carries
            // on, so no word is split. With no pause to cut at -- a monologue
            // without a breath -- the stretch ends where it stands, which is
            // honest, and is what 0.7's trimming amounted to anyway.
            if !ended && reading.outgrown() {
                match reading.cut_at_the_pause(&model, what, tell)? {
                    Outgrown::Cut => continue,
                    Outgrown::NoPause => ended = true,
                }
            }

            reading.read_if_due(ended, &model, what, tell)?;

            if ended {
                if let Some(last) =
                    release(&mut reading.progressive, Release::Finish, language, tell)
                {
                    reading.queue(last);
                }
                reading.clear();
                reading.say_what_it_is_doing(&segmenter, tell);
            }
        }
        Ok(())
    };
    let outcome = lap();

    if let Some(last) = release(&mut reading.progressive, Release::Finish, language, tell) {
        reading.queue(last);
    }
    reading.close(out, shared, tell);
    outcome
}

/// The audio of the stretch in hand, the words waiting to go out, and the
/// bookkeeping around both.
///
/// One value rather than a dozen locals, so the loop above stays short enough
/// to read and the things that consume a buffer — a due pass, a cut at a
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
    /// Phrases recognised and not yet taken by the composer. See the module
    /// doc for why this exists rather than a blocking hand-on.
    outbox: VecDeque<Said>,
    /// The backlog size last said, if a line about it is on the panel.
    backlog_said: Option<usize>,
    /// The microphone's dropped-sample count, watched for a climb.
    drops: Drops,
    /// What the stage last said it was doing, so it is said on change only.
    saying: Option<Doing>,
}

/// What became of a buffer that outgrew its target.
enum Outgrown {
    /// It was cut at a pause; the head was read and queued.
    Cut,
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
            outbox: VecDeque::new(),
            backlog_said: None,
            drops: Drops::new(),
            saying: None,
        }
    }

    /// Report hearing or listening, as the segmenter says, on change only.
    ///
    /// The same two states sentence mode reports: somebody is talking, or
    /// nobody is. The first version said "listening" once and left it --
    /// reported rather than inferred, but never updated -- so the dot never
    /// moved while somebody streamed a paragraph.
    fn say_what_it_is_doing(&mut self, segmenter: &Segmenter, tell: &Reporter) {
        let now = if segmenter.is_speaking() {
            Doing::Hearing
        } else {
            Doing::Listening
        };
        if self.saying != Some(now) {
            self.saying = Some(now);
            tell.say(Event::Now {
                stage: Stage::Stream,
                doing: now,
            });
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

    /// A phrase for the composer, when it has room.
    fn queue(&mut self, said: Said) {
        self.outbox.push_back(said);
    }

    /// Hand the composer everything it has room for, without waiting.
    ///
    /// `NobodyLeft` when the composer has gone — the session is over — and
    /// the caller returns. Afterwards the backlog line is brought up to date:
    /// said when the outbox holds [`BACKLOG_WORTH_A_LINE`] or more, re-said
    /// when the number changes, and withdrawn once it has drained.
    fn flush(&mut self, out: &Sender<Said>, shared: &Shared, tell: &Reporter) -> Handed {
        while let Some(next) = self.outbox.pop_front() {
            // Dropped at the person's request while it waited here.
            if shared.is_discarded(next.since()) {
                tell.say(Event::NotSaid {
                    stage: Stage::Stream,
                    text: next.text().to_owned(),
                    why: "dropped at your request".to_owned(),
                });
                continue;
            }
            match out.try_hand_on(next) {
                Offered::Taken => {}
                Offered::Full(back) => {
                    self.outbox.push_front(back);
                    break;
                }
                Offered::NobodyLeft(back) => {
                    self.outbox.push_front(back);
                    return Handed::NobodyLeft;
                }
            }
        }
        self.say_the_backlog(tell);
        Handed::On
    }

    /// The line about how far behind the voice is, kept true.
    fn say_the_backlog(&mut self, tell: &Reporter) {
        let waiting = self.outbox.len();
        if waiting >= BACKLOG_WORTH_A_LINE && self.backlog_said != Some(waiting) {
            self.backlog_said = Some(waiting);
            tell.say(Event::Commentary {
                about: Commentary::StreamingBacklog,
                line: Some(Advice::note(
                    format!(
                        "The voice is {waiting} phrases behind: you are talking faster than it \
                         can speak. Nothing is dropped; it catches up when you pause."
                    ),
                    Where::Voice,
                )),
            });
        } else if waiting == 0 && self.backlog_said.is_some() {
            self.backlog_said = None;
            tell.say(Event::Commentary {
                about: Commentary::StreamingBacklog,
                line: None,
            });
        }
    }

    /// The session is over: hand on what the composer can still take without
    /// waiting, and say what it cannot.
    ///
    /// Not said as dropped quietly, and not waited for: the composer is
    /// stopping too, and a stage that blocks on a stopping stage is a
    /// shutdown that hangs.
    fn close(mut self, out: &Sender<Said>, shared: &Shared, tell: &Reporter) {
        let _handed = self.flush(out, shared, tell);
        for left in self.outbox.drain(..) {
            tell.say(Event::NotSaid {
                stage: Stage::Stream,
                text: left.text().to_owned(),
                why: "the app stopped before it could be said".to_owned(),
            });
        }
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
    ) -> Result<(), StreamFault> {
        let due = self.last_pass.elapsed() >= self.progressive.next_pass_in();
        if self.buffer.is_empty() || !(due || ended) {
            return Ok(());
        }
        self.last_pass = Instant::now();
        if let Pass::Read { said: Some(said) } = one_pass(
            &self.buffer,
            model,
            &what.recognising,
            &mut self.progressive,
            tell,
        )? {
            self.outbox.push_back(said);
        }
        if !self.said_the_pace
            && let Some(pace) = self.progressive.lagging()
        {
            self.said_the_pace = true;
            say_the_pace(pace, &self.progressive, model, what, tell);
        }
        Ok(())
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
    ) -> Result<Outgrown, StreamFault> {
        let holding = seconds_of(self.buffer.len());
        let Some(at) = self
            .pauses
            .cut_at()
            .filter(|at| *at > 0 && *at < self.buffer.len())
        else {
            tracing::info!(
                seconds = holding.as_secs_f32(),
                "the buffer outgrew what can be re-read and holds no pause; ending this stretch"
            );
            return Ok(Outgrown::NoPause);
        };
        tracing::info!(
            seconds = holding.as_secs_f32(),
            cut_at = seconds_of(at).as_secs_f32(),
            "the buffer outgrew what can be re-read; cutting at the last pause"
        );
        let before_the_pause: Vec<f32> = self.buffer.drain(..at).collect();
        self.pauses.forget();
        self.last_pass = Instant::now();
        // What the head's pass heard decides what the cut carries across:
        // see `Progressive::cut`. A head the recogniser heard nothing in has
        // no transcript of its own, and the words already spoken are all
        // still ahead, in the tail about to be re-read.
        let head = match one_pass(
            &before_the_pause,
            model,
            &what.recognising,
            &mut self.progressive,
            tell,
        )? {
            Pass::Silent => Head::Silent,
            Pass::Read { said } => {
                if let Some(said) = said {
                    self.outbox.push_back(said);
                }
                Head::Read
            }
        };
        if let Some(last) = release(
            &mut self.progressive,
            Release::Cut(head),
            what.recognising.language,
            tell,
        ) {
            self.outbox.push_back(last);
        }
        Ok(Outgrown::Cut)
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
    tell.say(Event::Commentary {
        about: Commentary::StreamingPace,
        line: Some(Advice::note(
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
        )),
    });
}

fn seconds_of(samples: usize) -> Duration {
    let rate = u64::from(SampleRate::recognition().into_inner());
    Duration::from_millis(
        u64::try_from(samples).unwrap_or(0).saturating_mul(1000) / rate.max(1),
    )
}

/// How a stretch ends: the utterance ended, or the buffer was cut at a pause.
///
/// Two ends, two forgettings — see [`voice2tts_core::streaming::Progressive::cut`]
/// for what a cut keeps that a finish does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Release {
    /// The speaker stopped; everything held is released and forgotten.
    Finish,
    /// The buffer outgrew its target and was cut; the head is released and
    /// what was spoken from the tail is carried into the next stretch.
    Cut(Head),
}

/// What one pass produced.
///
/// `Silent` is distinct from "read, and nothing new settled": the stage that
/// cuts at a pause has to know whether the head's pass left a transcript
/// behind, because that decides what the cut carries across.
#[derive(Debug)]
enum Pass {
    /// The recogniser heard nothing, or too little to read.
    Silent,
    /// The recogniser read it; a phrase settled, or nothing new did.
    Read {
        /// The phrase that settled, if one did.
        said: Option<Said>,
    },
}

/// Whatever a stretch was holding back, as a phrase for the composer.
///
/// The last words of an utterance are the ones most likely to be waiting for a
/// full stop that never comes, so they are the ones that go missing without
/// this. `finish` also forgets the utterance, so the callers that reach here
/// without a fresh pass first (loop exit) drop audio that arrived after the
/// last pass — the same as before the reset moved inside, and the price of
/// never speaking a word twice.
///
/// Said as [`Event::Recognised`] first, exactly as a pass says its words: the
/// terminal shows what was heard the moment it was heard. `None` when there
/// was nothing held back.
fn release(
    progressive: &mut voice2tts_core::streaming::Progressive,
    how: Release,
    language: Heard,
    tell: &Reporter,
) -> Option<Said> {
    let last = match how {
        Release::Finish => progressive.finish(),
        Release::Cut(head) => progressive.cut(head),
    };
    if last.trim().is_empty() {
        return None;
    }
    tracing::debug!(text = %last, "releasing what was held back");
    tell.say(Event::Recognised {
        text: last.clone(),
        language,
    });
    // Stamped here: a stretch has no single end, and the words are as
    // fresh as the last pass that settled them.
    Some(Said::new(
        last,
        language,
        Source::Microphone,
        Instant::now(),
    ))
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

/// Re-read the buffer once; whatever has settled, as a phrase for the
/// composer.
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
) -> Result<Pass, StreamFault> {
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
        Transcript::TooShort(_) | Transcript::Silence => return Ok(Pass::Silent),
    };
    let passed = progressive.push(&heard, took, audio.duration());
    if !passed.has_speech() {
        return Ok(Pass::Read { said: None });
    }

    tell.say(Event::Recognised {
        text: passed.speakable().to_owned(),
        language: what.language,
    });
    Ok(Pass::Read {
        said: Some(Said::new(
            passed.speakable().to_owned(),
            what.language,
            Source::Microphone,
            Instant::now(),
        )),
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use voice2tts_core::endpoint::Endpointing;
    use voice2tts_core::language::Language;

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

    fn phrase(text: &str) -> Said {
        Said::new(
            text.to_owned(),
            Heard::new(Language::English),
            Source::Microphone,
            Instant::now(),
        )
    }

    /// A `Reading` with no microphone behind it, for the outbox tests.
    fn reading() -> Reading {
        Reading {
            pending: Vec::new(),
            buffer: Vec::new(),
            pauses: pauses(),
            progressive: voice2tts_core::streaming::Progressive::new(
                voice2tts_core::streaming::Streaming::default(),
            ),
            last_pass: Instant::now(),
            said_the_pace: false,
            outbox: VecDeque::new(),
            backlog_said: None,
            drops: Drops::new(),
            saying: None,
        }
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

    /// The tail of a stretch is said as heard before it becomes a phrase:
    /// the terminal shows it the moment it is known, exactly as a pass does.
    #[test]
    fn releasing_says_what_was_heard_and_returns_the_phrase() {
        use voice2tts_core::streaming::{Progressive, Streaming};

        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let mut progressive = Progressive::new(Streaming::default());
        let _first = progressive.push(
            "the last words",
            Duration::from_millis(50),
            Duration::from_secs(3),
        );
        let last = release(
            &mut progressive,
            Release::Finish,
            Heard::new(Language::English),
            &tell,
        );
        assert_eq!(
            last.as_ref().map(Said::text),
            Some("the last words"),
            "the tail was not returned as a phrase"
        );
        let said = news.take_ready();
        assert!(
            matches!(
                said.as_slice(),
                [Event::Recognised { text, language: _ }] if text == "the last words"
            ),
            "{said:?}"
        );
        assert!(
            release(
                &mut progressive,
                Release::Finish,
                Heard::new(Language::English),
                &tell
            )
            .is_none(),
            "a second release found words that were already released"
        );
    }

    /// The stage never waits for the composer: phrases it has no room for
    /// wait in the outbox, in order, and go when it has -- and the backlog
    /// is said when it is worth saying, and withdrawn when it has drained.
    #[test]
    fn phrases_wait_in_the_outbox_rather_than_blocking_the_microphone() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        // A stage link holds two.
        let (out, composer) = crate::link::link::<Said>();
        let mut reading = reading();
        for text in ["one", "two", "three", "four", "five"] {
            reading.queue(phrase(text));
        }

        assert_eq!(reading.flush(&out, &Shared::new(), &tell), Handed::On);
        assert_eq!(reading.outbox.len(), 3, "two went, three wait");
        let lines = news.take_ready();
        assert!(
            lines.iter().any(|line| matches!(
                line,
                Event::Commentary {
                    about: Commentary::StreamingBacklog,
                    line: Some(_)
                }
            )),
            "three waiting phrases were not worth a line: {lines:?}"
        );

        // The composer takes its two; the next two go, in order.
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("one".to_owned())
        );
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("two".to_owned())
        );
        assert_eq!(reading.flush(&out, &Shared::new(), &tell), Handed::On);
        assert_eq!(reading.outbox.len(), 1);
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("three".to_owned())
        );
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("four".to_owned())
        );
        assert_eq!(reading.flush(&out, &Shared::new(), &tell), Handed::On);
        assert!(reading.outbox.is_empty());
        let later = news.take_ready();
        assert!(
            later.iter().any(|line| matches!(
                line,
                Event::Commentary {
                    about: Commentary::StreamingBacklog,
                    line: None
                }
            )),
            "the backlog drained and the line was not withdrawn: {later:?}"
        );
    }

    /// "Drop what is waiting" empties the outbox too: a phrase that entered
    /// before the mark is said as not said, one that entered after it goes.
    #[test]
    fn a_discard_empties_the_outbox_and_says_so() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let (out, composer) = crate::link::link::<Said>();
        let shared = Shared::new();
        let mut reading = reading();
        reading.queue(phrase("stale"));
        std::thread::sleep(Duration::from_millis(2));
        shared.discard_pending();
        std::thread::sleep(Duration::from_millis(2));
        reading.queue(phrase("fresh"));
        assert_eq!(reading.flush(&out, &shared, &tell), Handed::On);
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("fresh".to_owned()),
            "the fresh phrase did not go, or the stale one did"
        );
        let lines = news.take_ready();
        assert!(
            lines.iter().any(|line| matches!(
                line,
                Event::NotSaid { stage: Stage::Stream, text, why: _ } if text == "stale"
            )),
            "the stale phrase vanished without a word: {lines:?}"
        );
    }

    /// When the session ends, what the composer could not take is said as
    /// not said -- never dropped quietly, and never waited for.
    #[test]
    fn closing_says_what_could_not_be_handed_on() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let (out, composer) = crate::link::link::<Said>();
        let mut reading = reading();
        for text in ["one", "two", "three"] {
            reading.queue(phrase(text));
        }
        reading.close(&out, &Shared::new(), &tell);
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("one".to_owned())
        );
        assert_eq!(
            composer.next().map(|said| said.text().to_owned()),
            Some("two".to_owned())
        );
        let lines = news.take_ready();
        assert!(
            lines.iter().any(|line| matches!(
                line,
                Event::NotSaid { stage: Stage::Stream, text, why: _ } if text == "three"
            )),
            "the third phrase vanished: {lines:?}"
        );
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
