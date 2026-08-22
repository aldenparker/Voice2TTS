//! The window's state, with no window in it.
//!
//! Everything the interface shows lives here, and everything the engine's
//! events change changes *here* — [`ShellState::saw`] is a plain state
//! transition, so "a stop during playback must not close the review modal"
//! is a unit test instead of a bug report. The impure rim — the Slint
//! handles, the running session, the worker threads — stays in
//! [`super::Shell`], which delegates every event to this.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use std::time::Instant;
use voice2tts_engine::events::Commentary;

use voice2tts_engine::events::Doing;

use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::plan::Plan;
use voice2tts_core::settings::{RawSettings, Settings};
use voice2tts_engine::downloads::{self, Have, Published, Row};
use voice2tts_engine::events::{Delivering, Event, Stage, Ticket};
use voice2tts_engine::places::Places;

use crate::Spoken;
use crate::form::Found;

/// How many utterances the history keeps.
///
/// Enough to find the one you want to say again, bounded because an app left
/// running all day must not grow without limit. 0.7's history had no bound at
/// all.
pub(super) const REMEMBERED: usize = 200;

/// Everything worth showing, kept by who said it.
///
/// One `Vec` was the bug: `replan` assigned the whole list, wiping the
/// dictionary, hotkey and session advice every time Save rebuilt the plan,
/// while `Event::Advises` pushed into it without bound. Here each source is
/// replaced only by the operation that produces it, so nothing true
/// vanishes and nothing stale survives — and the engine's running
/// commentary is one line per subject, replaced by the next sentence on the
/// same subject and cleared when the session ends.
#[derive(Debug, Default)]
pub(super) struct AdviceBoard {
    /// From parsing the settings file. Replaced on open and on re-parse.
    parse: Vec<Advice>,
    /// From the startup ceremony — espeak's data, the runtime.
    boot: Vec<Advice>,
    /// From registering the global keys. Replaced on each rebind.
    bind: Vec<Advice>,
    /// From building the session. Replaced on each start.
    session: Vec<Advice>,
    /// From scanning the voices directory. Replaced with each plan.
    scan: Vec<Advice>,
    /// From listing the audio devices. Replaced with each look.
    devices: Vec<Advice>,
    /// From applying the autostart choice. Replaced on each Save.
    startup: Vec<Advice>,
    /// The dead-microphone warning, while it holds.
    ///
    /// One slot, not a ring entry: it is a *condition*, set when the
    /// microphone goes silent and cleared when sound returns or the session
    /// ends. As a ring entry it stayed on screen after the person had fixed
    /// the device — which teaches them the panel lies.
    microphone: Option<Advice>,
    /// What the engine said while running: the latest line per subject.
    ///
    /// A map, not a ring. The ring it replaces kept thirty-two lines and
    /// showed "streaming is re-reading every…" once per session the person
    /// had started, each with last session's numbers. One subject, one line.
    engine: BTreeMap<Commentary, Advice>,
}

impl AdviceBoard {
    /// Everything on the board, in a stable source order.
    pub(super) fn all(&self) -> impl Iterator<Item = &Advice> {
        self.parse
            .iter()
            .chain(&self.boot)
            .chain(&self.bind)
            .chain(&self.session)
            .chain(&self.scan)
            .chain(&self.devices)
            .chain(&self.startup)
            .chain(self.microphone.as_slice())
            .chain(self.engine.values())
    }

    /// Replace what parsing the settings said.
    pub(super) fn parsed(&mut self, advice: Vec<Advice>) {
        self.parse = advice;
    }

    /// Replace what the startup ceremony said.
    pub(super) fn booted(&mut self, advice: Vec<Advice>) {
        self.boot = advice;
    }

    /// Replace what key registration said.
    pub(super) fn bound(&mut self, advice: Vec<Advice>) {
        self.bind = advice;
    }

    /// Replace what building the session said.
    pub(super) fn session_built(&mut self, advice: Vec<Advice>) {
        self.session = advice;
    }

    /// Replace what the voice scan said.
    pub(super) fn scanned(&mut self, advice: Vec<Advice>) {
        self.scan = advice;
    }

    /// Replace what listing the audio devices said.
    pub(super) fn devices_listed(&mut self, advice: Vec<Advice>) {
        self.devices = advice;
    }

    /// Replace what applying the autostart choice said.
    pub(super) fn startup_applied(&mut self, advice: Vec<Advice>) {
        self.startup = advice;
    }

    /// The microphone went silent, or came back.
    fn microphone(&mut self, warning: Option<Advice>) {
        self.microphone = warning;
    }

    /// Keep something the engine said while running: the latest line on
    /// that subject replaces the one before it, and nothing more to say on
    /// it takes the line down.
    fn commented(&mut self, about: Commentary, line: Option<Advice>) {
        match line {
            Some(advice) => {
                let _previous = self.engine.insert(about, advice);
            }
            None => {
                let _withdrawn = self.engine.remove(&about);
            }
        }
    }

    /// The session ended; its commentary goes with it.
    fn session_over(&mut self) {
        self.engine.clear();
    }
}

/// What the available section says until somebody asks.
pub(super) const NOT_ASKED: &str =
    "Press the button to ask what is published. Nothing is asked until you do.";

/// What a history row says until the voice has spoken it.
const WAITING: &str = "waiting for the voice";

/// The review on screen: which one, since when, and its text.
///
/// The text lives here rather than only in the window property, so the state
/// alone answers "what is being reviewed" and a render can always repaint the
/// modal from scratch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Review {
    pub(super) ticket: Ticket,
    pub(super) since: Instant,
    pub(super) text: String,
}

/// Something that went wrong, and the one thing the window can offer for it.
///
/// Shown in a modal, one at a time, until dismissed. The header line used to
/// carry these and cut them off at the width of the row, which is how "espeak
/// data is not beside the binary, looked in …" arrived as "espeak data is not
/// bes". An error that nobody can read is an error nobody reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Problem {
    pub(super) text: String,
    pub(super) remedy: Remedy,
}

/// What the modal offers beside Dismiss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Remedy {
    /// A tab where a setting reaches it: the Fix button turns to it.
    Fix(Where),
    /// Nothing in the settings reaches it: the bug report button.
    Report,
}

impl Problem {
    /// A piece of serious advice, as a problem.
    ///
    /// Advice names where it is acted on; when that place is a tab the
    /// remedy is to turn to it, and when it is the installation itself
    /// ([`Where::Install`]) there is no tab and the remedy is the report.
    fn about(advice: &Advice) -> Self {
        let remedy = crate::choices::tab_for(advice.at())
            .map_or(Remedy::Report, |_tab| Remedy::Fix(advice.at()));
        Self {
            text: advice.text().to_owned(),
            remedy,
        }
    }
}

/// Everything the interface holds that is not a handle.
///
/// No Slint type appears below this line, and no method here touches a
/// window: painting is [`super::Shell::render`]'s job, off this data.
pub(super) struct ShellState {
    /// What is on disk. Undo goes back to this.
    pub(super) saved: RawSettings,
    /// What the form holds. Rules are edited here directly.
    pub(super) editing: RawSettings,
    /// The checked form of `saved`, which is what the graph runs from.
    pub(super) settings: Settings,
    /// What is installed, discovered once and on request.
    pub(super) found: Found,
    /// What the app would do, once there is enough installed to say.
    pub(super) plan: Option<Plan>,
    /// Everything worth saying, kept by who said it.
    pub(super) advice: AdviceBoard,
    /// Every virtual cable this machine offers, best first.
    pub(super) cables: Vec<voice2tts_core::cable::Cable>,
    /// What each stage last said it was doing.
    ///
    /// Latest *per stage*, not last-writer-wins: four stages report into one
    /// channel, and folding them any other way is how "hearing" and
    /// "thinking" flapped ten times a second. What the person sees is
    /// [`ShellState::doing_now`]'s fold of this.
    pub(super) doing: BTreeMap<Stage, Doing>,
    pub(super) history: Vec<Spoken>,
    /// The review on screen, if any.
    pub(super) review: Option<Review>,
    /// One short sentence for the header: what just happened that is not an
    /// error — "nothing is running", "the clipboard is empty", "wrote the
    /// report". Errors do not go here; they go to `problems`.
    pub(super) notice: String,
    /// What went wrong and has not been dismissed, oldest first. The front
    /// is the one on screen.
    problems: VecDeque<Problem>,
    /// The serious advice already raised as a problem, by its text, so each
    /// sentence is raised once for as long as it stands.
    announced: BTreeSet<String>,
    /// What the last loopback test found, as a sentence.
    pub(super) proof: String,
    /// What a fresh install is still missing, as a sentence.
    pub(super) missing: Option<String>,
    /// What the last update check found, as a sentence.
    pub(super) release: String,
    /// What the first run last said.
    pub(super) progress: String,
    /// The Models page: what is on disk, as rows.
    pub(super) installed: Vec<Row>,
    /// The Models page: what is published and not yet here, as rows.
    pub(super) available: Vec<Row>,
    /// What the three sources publish, once somebody has asked. `None` is
    /// "not asked", which the page says — and it is the whole reason the
    /// list is not just fetched: the servers are contacted on a press, not
    /// on a tab.
    pub(super) published: Option<Published>,
    /// What the page says above the available list.
    pub(super) published_status: String,
    /// What the one running fetch last said, or empty.
    pub(super) fetch_progress: String,
    /// Whether something happened that should bring the window to the front.
    ///
    /// A flag consumed by the render rather than a `window.show()` inside
    /// event handling, so the decision "a review needs eyes on it" is
    /// testable and the window call happens in the one place that paints.
    wants_front: bool,
}

impl ShellState {
    /// The state as `open` worked it out.
    ///
    /// The cables are derived from `found` here rather than passed, because
    /// they are never anything else — everywhere `found` changes, the cable
    /// list has to change with it.
    pub(super) fn new(
        saved: RawSettings,
        settings: Settings,
        parse_advice: Vec<Advice>,
        found: Found,
        plan: Option<Plan>,
        missing: Option<String>,
    ) -> Self {
        let cables = super::cables_among(&found);
        let mut advice = AdviceBoard::default();
        advice.parsed(parse_advice);
        Self {
            editing: saved.clone(),
            saved,
            settings,
            found,
            plan,
            advice,
            cables,
            doing: BTreeMap::new(),
            history: Vec::new(),
            review: None,
            notice: String::new(),
            problems: VecDeque::new(),
            announced: BTreeSet::new(),
            proof: String::new(),
            missing,
            release: String::new(),
            progress: String::new(),
            installed: Vec::new(),
            available: Vec::new(),
            published: None,
            published_status: String::from(NOT_ASKED),
            fetch_progress: String::new(),
            wants_front: false,
        }
    }

    /// Rebuild the Models page from what is installed now.
    ///
    /// Called wherever `found` or the published list changes. The engine
    /// decides every word on the page; this hands it the proved voices and
    /// the model directories the window already knows.
    pub(super) fn refresh_models(&mut self, places: &Places) {
        let present = |offered: &[crate::form::Offered]| -> Vec<String> {
            offered
                .iter()
                .filter_map(|one| match *one {
                    crate::form::Offered::Here(ref name) => Some(name.clone()),
                    crate::form::Offered::Missing(_) => None,
                })
                .collect()
        };
        let have = Have::look(
            places,
            present(&self.found.voices),
            present(&self.found.models),
        );
        self.installed = downloads::installed(&have, self.published.as_ref());
        self.available = self
            .published
            .as_ref()
            .map_or_else(Vec::new, |published| downloads::available(&have, published));
    }

    /// Apply one engine event.
    ///
    /// `now` is an argument so this stays a function of its inputs — the one
    /// thing here that would otherwise read a clock is the review's start
    /// time.
    pub(super) fn saw(&mut self, event: Event, now: Instant) {
        match event {
            Event::Now { stage, doing } => {
                let _previous = self.doing.insert(stage, doing);
            }
            // The terminal prints what was heard the moment it was heard; the
            // history does not pair by it -- `Composed` carries its own
            // `heard`, because pairing by order put the second phrase's
            // words on the first phrase's row whenever two were recognised
            // before one was composed.
            Event::Recognised {
                text: _,
                language: _,
            } => {}
            Event::Composed {
                text,
                language,
                source,
                heard,
            } => {
                // The row appears now, the moment the words exist, and is
                // filled in when the voice has spoken them -- or has not.
                self.history.insert(
                    0,
                    Spoken {
                        heard: heard.into(),
                        said: text.into(),
                        source: source.to_string().into(),
                        language: language.language().name().into(),
                        status: WAITING.into(),
                        pending: true,
                    },
                );
                self.history.truncate(REMEMBERED);
            }
            Event::Spoke {
                text,
                language: _,
                source: _,
                latency,
            } => {
                // The oldest row still waiting is the one the voice just
                // spoke: the stages are a queue, and it drains in order. The
                // text is taken from the event, because a review may have
                // edited it on the way.
                if let Some(row) = self.oldest_pending() {
                    row.said = text.into();
                    row.status =
                        format!("spoken after {:.1} s", latency.as_secs_f32()).into();
                    row.pending = false;
                }
            }
            Event::HeardNothing { why } => self.notice = why,
            Event::Reviewing {
                ticket,
                text,
                language: _,
            } => {
                self.review = Some(Review {
                    ticket,
                    since: now,
                    text,
                });
                // A review nobody can see is a review nobody answers, and
                // the stage will time it out. Asking for the window is the
                // only honest thing to do with a modal question.
                self.wants_front = true;
            }
            Event::NotSaid { stage, text, why } => {
                // Only the review stage's own NotSaid closes the modal.
                // Anybody's would close a modal about a DIFFERENT utterance
                // -- one the stage is still waiting on -- the moment a stop
                // key cut the previous sentence's playback.
                if stage == Stage::Review {
                    self.review = None;
                }
                // The history carries the outcome too. A sentence that was
                // composed and then not said fills in its waiting row; one
                // lost before composing never had a row, and gets one now.
                // Which is which is the engine's to say -- see
                // `Stage::after_composing`. Filling the oldest waiting row
                // for every stage was the shipped bug: a phrase the stream
                // dropped stamped "not said" on a sentence the voice was
                // about to speak.
                if stage.after_composing()
                    && let Some(row) = self.oldest_pending()
                {
                    row.status = format!("not said: {why}").into();
                    row.pending = false;
                } else {
                    self.history.insert(
                        0,
                        Spoken {
                            heard: text.clone().into(),
                            said: text.clone().into(),
                            source: String::new().into(),
                            language: String::new().into(),
                            status: format!("not said: {why}").into(),
                            pending: false,
                        },
                    );
                    self.history.truncate(REMEMBERED);
                }
                self.notice = format!("{why}: {text}");
            }
            Event::Commentary { about, line } => self.advice.commented(about, line),
            Event::Microphone { device, delivering } => match delivering {
                Delivering::Silence => self.advice.microphone(Some(Advice::serious(
                    voice2tts_core::silence::Watch::describe(&device),
                    voice2tts_core::advice::Where::Audio,
                ))),
                Delivering::Sound => self.advice.microphone(None),
            },
            // Restarting is the degrade; it is worth the header line and not
            // a modal, because the stage is about to be back. Stopping is
            // the collapse, and that is what the modal is for.
            Event::Recovering { stage, why } => {
                self.notice = format!("{stage} is restarting: {why}");
            }
            Event::Stopped { stage, why } => {
                self.failed(format!("{stage} has stopped: {why}"));
            }
        }
    }

    /// The one working state the person sees.
    ///
    /// The most *active* thing any stage reported: somebody wants to know
    /// the app is speaking even while the listener idles, and that it is
    /// still listening even while the speaker rests. Presentation order is
    /// decided here, in the interface — the enum itself stays semantic.
    pub(super) fn doing_now(&self) -> Doing {
        let mut shown = Doing::Idle;
        for reported in self.doing.values() {
            if activity(*reported) > activity(shown) {
                shown = *reported;
            }
        }
        shown
    }

    /// Everything rests between sessions.
    ///
    /// Called when the graph stops, so the next session starts from a clean
    /// board instead of whatever the last one was doing when it ended.
    pub(super) fn rested(&mut self) {
        self.doing.clear();
        // A row still waiting when the session ends will not be filled by
        // anybody: the stages say what they could not say on the way out,
        // and this is the net under them.
        for row in self.history.iter_mut().filter(|row| row.pending) {
            row.status = "not said: the session ended first".into();
            row.pending = false;
        }
        // The next session watches its own microphone afresh; a warning
        // about the last one's would stand in front of a device that has
        // since been changed in the settings. Its commentary -- the pace it
        // managed -- goes the same way, for the same reason.
        self.advice.microphone(None);
        self.advice.session_over();
    }

    /// Something failed, and nothing in the settings reaches it.
    ///
    /// Queued behind whatever is already on screen; the same sentence is not
    /// queued twice, so a stage that reports its death on every tick shows
    /// one modal rather than a hundred.
    pub(super) fn failed(&mut self, text: String) {
        self.raise(Problem {
            text,
            remedy: Remedy::Report,
        });
    }

    /// Raise every serious piece of advice that has not been raised yet.
    ///
    /// Called before each paint. Serious advice means the far end will hear
    /// something wrong, and a line in the panel at the bottom is not how
    /// anybody finds that out. Each sentence is raised once for as long as
    /// it stands; one that clears and comes back — a microphone that dies
    /// twice — is raised again, because that is twice.
    pub(super) fn raise_new_advice(&mut self) {
        let plan_advice: &[Advice] = self.plan.as_ref().map_or(&[], Plan::advice);
        let serious = || {
            self.advice
                .all()
                .chain(plan_advice)
                .filter(|one| one.is_serious())
        };
        let standing: BTreeSet<String> =
            serious().map(|one| one.text().to_owned()).collect();
        let fresh: Vec<Problem> = serious()
            .filter(|one| !self.announced.contains(one.text()))
            .map(Problem::about)
            .collect();
        self.announced = standing;
        for problem in fresh {
            self.raise(problem);
        }
    }

    /// The problem on screen, if any.
    pub(super) fn problem(&self) -> Option<&Problem> {
        self.problems.front()
    }

    /// Take the problem on screen down; the next one, if any, shows.
    pub(super) fn dismiss_problem(&mut self) -> Option<Problem> {
        self.problems.pop_front()
    }

    /// Queue a problem, unless the same sentence is already waiting.
    ///
    /// A problem asks for the window the way a review does: a modal behind
    /// a full-screen game is a modal nobody reads.
    fn raise(&mut self, problem: Problem) {
        if self
            .problems
            .iter()
            .any(|queued| queued.text == problem.text)
        {
            return;
        }
        self.problems.push_back(problem);
        self.wants_front = true;
    }

    /// The history row that has been waiting for the voice the longest.
    ///
    /// Newest rows sit at the front, so the oldest waiting one is the last
    /// pending row — the head of the queue the stages are draining.
    fn oldest_pending(&mut self) -> Option<&mut Spoken> {
        self.history.iter_mut().rev().find(|row| row.pending)
    }

    /// Whether the window should be brought to the front, once.
    ///
    /// Consuming, so one review shows the window one time rather than every
    /// render for as long as the modal is up.
    pub(super) fn take_wants_front(&mut self) -> bool {
        std::mem::take(&mut self.wants_front)
    }

    /// How long the person has left to answer, as a sentence.
    pub(super) fn countdown(&self, now: Instant) -> String {
        let Some(patience) = self.settings.review() else {
            return String::new();
        };
        let Some(ref review) = self.review else {
            return String::new();
        };
        let whole = u64::from(patience.into_inner());
        let left = whole.saturating_sub(now.duration_since(review.since).as_secs());
        format!("{left} s left")
    }
}

/// How much a working state is worth showing over another.
const fn activity(doing: Doing) -> u8 {
    match doing {
        Doing::Idle => 0,
        Doing::Listening => 1,
        Doing::Hearing => 2,
        Doing::Thinking => 3,
        Doing::Speaking => 4,
    }
}

#[cfg(test)]
mod tests {
    use voice2tts_core::language::{Language, Spoken as SpokenLanguage};
    use voice2tts_engine::events::Source;

    use super::*;

    fn fresh() -> ShellState {
        let (settings, advice) = RawSettings::default().parse();
        ShellState::new(
            RawSettings::default(),
            settings,
            advice,
            Found::new(Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            None,
            None,
        )
    }

    fn reviewing(state: &mut ShellState, text: &str) -> Ticket {
        let ticket = Ticket::first().next();
        state.saw(
            Event::Reviewing {
                ticket,
                text: text.to_owned(),
                language: SpokenLanguage::new(Language::English),
            },
            Instant::now(),
        );
        ticket
    }

    /// The bug the validation pass found before it shipped: a stop pressed
    /// while the *previous* sentence played emitted `NotSaid` from the speak
    /// stage, and the shell answered by closing a modal about a different
    /// utterance — one the review stage was still waiting on.
    #[test]
    fn a_speak_stages_not_said_leaves_the_review_modal_up() {
        let mut state = fresh();
        let _shown = reviewing(&mut state, "the second sentence");

        state.saw(
            Event::NotSaid {
                stage: Stage::Speak,
                text: "the first sentence".to_owned(),
                why: "stopped part way through".to_owned(),
            },
            Instant::now(),
        );
        assert!(
            state.review.is_some(),
            "a stop during playback dismissed somebody else's review"
        );
    }

    /// And the review stage's own verdict does close it.
    #[test]
    fn the_review_stages_own_not_said_closes_the_modal() {
        let mut state = fresh();
        let _shown = reviewing(&mut state, "no thanks");
        state.saw(
            Event::NotSaid {
                stage: Stage::Review,
                text: "no thanks".to_owned(),
                why: "discarded".to_owned(),
            },
            Instant::now(),
        );
        assert!(state.review.is_none());
    }

    /// A review asks for the window exactly once — not on every render for
    /// as long as the modal is up.
    #[test]
    fn a_review_wants_the_window_front_once() {
        let mut state = fresh();
        assert!(!state.take_wants_front());
        let _shown = reviewing(&mut state, "look at this");
        assert!(state.take_wants_front());
        assert!(!state.take_wants_front(), "it asked twice");
    }

    /// A stage that stopped is an error, and an error is a modal — with the
    /// bug report as its remedy, because no setting brings a dead stage
    /// back. Reported once, however many times the event repeats.
    #[test]
    fn a_stopped_stage_raises_one_problem_to_report() {
        let mut state = fresh();
        for _again in 0..3 {
            state.saw(
                Event::Stopped {
                    stage: Stage::Speak,
                    why: "the device went away".to_owned(),
                },
                Instant::now(),
            );
        }
        let shown = state.problem().expect("a problem on screen");
        assert!(shown.text.contains("speak has stopped"), "{}", shown.text);
        assert_eq!(shown.remedy, Remedy::Report);
        assert!(
            state.take_wants_front(),
            "an error did not ask for the window"
        );
        assert!(state.dismiss_problem().is_some());
        assert!(
            state.problem().is_none(),
            "the same sentence was queued twice"
        );
    }

    /// Serious advice becomes a problem once, stays quiet while it stands,
    /// and is raised again if it clears and comes back. Its remedy is the
    /// tab it names.
    #[test]
    fn serious_advice_is_raised_once_until_it_clears() {
        let mut state = fresh();
        let warning = || vec![Advice::serious("no hotkey".to_owned(), Where::Triggers)];
        state.advice.bound(warning());
        state.raise_new_advice();
        assert_eq!(
            state.problem().map(|shown| shown.remedy),
            Some(Remedy::Fix(Where::Triggers))
        );
        let _dismissed = state.dismiss_problem();

        state.raise_new_advice();
        assert!(
            state.problem().is_none(),
            "raised again while it still stood"
        );

        state.advice.bound(Vec::new());
        state.raise_new_advice();
        state.advice.bound(warning());
        state.raise_new_advice();
        assert!(state.problem().is_some(), "it came back and nobody said so");
    }

    /// Advice about the installation names no tab, so its remedy is the
    /// report — not a Fix button that turns to a page where nothing can be
    /// done, which is what the espeak-data advice used to offer.
    #[test]
    fn advice_no_tab_reaches_is_reported_instead() {
        let mut state = fresh();
        state.advice.booted(vec![Advice::serious(
            "espeak-ng's data is not beside the binary".to_owned(),
            Where::Install,
        )]);
        state.raise_new_advice();
        assert_eq!(
            state.problem().map(|shown| shown.remedy),
            Some(Remedy::Report)
        );
    }

    /// A note is not an error. The panel lists it; nothing pops up.
    #[test]
    fn a_note_is_not_raised() {
        let mut state = fresh();
        state.advice.bound(vec![Advice::note(
            "sixteen threads".to_owned(),
            Where::Advanced,
        )]);
        state.raise_new_advice();
        assert!(state.problem().is_none());
    }

    /// Problems show one at a time, oldest first, and Dismiss moves to the
    /// next.
    #[test]
    fn problems_show_in_order_and_dismiss_one_at_a_time() {
        let mut state = fresh();
        state.failed("first".to_owned());
        state.failed("second".to_owned());
        assert_eq!(
            state.problem().map(|shown| shown.text.as_str()),
            Some("first")
        );
        let _gone = state.dismiss_problem();
        assert_eq!(
            state.problem().map(|shown| shown.text.as_str()),
            Some("second")
        );
        let _gone = state.dismiss_problem();
        assert!(state.problem().is_none());
    }

    /// A `NotSaid` from before the composer is about a sentence that never
    /// had a row. It gets one of its own, and the sentence that IS waiting
    /// for the voice keeps waiting -- the first version stamped the dropped
    /// phrase's fate onto it.
    #[test]
    fn a_not_said_from_before_composing_does_not_take_somebody_elses_row() {
        let mut state = fresh();
        state.saw(
            Event::Composed {
                text: "the one the voice has".to_owned(),
                language: SpokenLanguage::new(Language::English),
                source: Source::Microphone,
                heard: "the one the voice has".to_owned(),
            },
            Instant::now(),
        );
        state.saw(
            Event::NotSaid {
                stage: Stage::Stream,
                text: "a dropped phrase".to_owned(),
                why: "dropped at your request".to_owned(),
            },
            Instant::now(),
        );
        assert_eq!(state.history.len(), 2, "{:?}", state.history);
        let waiting = state.history.last().expect("two rows");
        assert!(waiting.pending, "the voice's sentence was written off");
        let dropped = state.history.first().expect("two rows");
        assert_eq!(dropped.said.as_str(), "a dropped phrase");
        assert!(dropped.status.as_str().contains("dropped"));
    }

    /// Rows still waiting when the session ends are told so, not left
    /// "waiting for the voice" until the window closes.
    #[test]
    fn resting_settles_every_row_still_waiting() {
        let mut state = fresh();
        state.saw(
            Event::Composed {
                text: "never reached".to_owned(),
                language: SpokenLanguage::new(Language::English),
                source: Source::Typed,
                heard: "never reached".to_owned(),
            },
            Instant::now(),
        );
        state.rested();
        let row = state.history.first().expect("one row");
        assert!(!row.pending);
        assert!(row.status.as_str().contains("not said"), "{}", row.status);
    }

    /// The fold: the most active stage wins, and a stage saying "idle"
    /// hands the display back instead of leaving its last word standing.
    #[test]
    fn the_most_active_stage_is_what_shows() {
        let mut state = fresh();
        assert_eq!(state.doing_now(), Doing::Idle);

        state.saw(
            Event::Now {
                stage: Stage::Listen,
                doing: Doing::Listening,
            },
            Instant::now(),
        );
        state.saw(
            Event::Now {
                stage: Stage::Speak,
                doing: Doing::Speaking,
            },
            Instant::now(),
        );
        assert_eq!(state.doing_now(), Doing::Speaking);

        // The speaker rests; the listener's state shows again -- the flap
        // this replaces was last-writer-wins between exactly these two.
        state.saw(
            Event::Now {
                stage: Stage::Speak,
                doing: Doing::Idle,
            },
            Instant::now(),
        );
        assert_eq!(state.doing_now(), Doing::Listening);
    }

    /// The sticky-warning bug: a dead microphone was reported as advice
    /// that nothing could take back, so fixing the device left the sentence
    /// on screen. It is a level now — it goes when sound returns, and when
    /// the session that watched that device ends.
    #[test]
    fn the_dead_microphone_warning_goes_when_sound_returns() {
        let mut state = fresh();
        let silent = Event::Microphone {
            device: "VBMatrix Out 0".to_owned(),
            delivering: Delivering::Silence,
        };
        state.saw(silent.clone(), Instant::now());
        let shown: Vec<String> = state.advice.all().map(ToString::to_string).collect();
        assert!(
            shown.iter().any(|one| one.contains("VBMatrix Out 0")),
            "{shown:?}"
        );

        state.saw(
            Event::Microphone {
                device: "VBMatrix Out 0".to_owned(),
                delivering: Delivering::Sound,
            },
            Instant::now(),
        );
        assert!(
            state.advice.all().next().is_none(),
            "the warning outlived the fault"
        );

        // And a session ending takes it with it: the next one watches afresh.
        state.saw(silent, Instant::now());
        state.rested();
        assert!(
            state.advice.all().next().is_none(),
            "it survived the session"
        );
    }

    /// The wipe that motivated the board: rebuilding the plan replaces the
    /// parse and scan slots and must leave everything the keys and the
    /// session said standing.
    #[test]
    fn replanning_does_not_wipe_the_other_sources() {
        let mut board = AdviceBoard::default();
        board.bound(vec![Advice::serious(
            "no hotkey".to_owned(),
            Where::Triggers,
        )]);
        board.session_built(vec![Advice::serious(
            "sixteen threads".to_owned(),
            Where::Advanced,
        )]);

        // What replan does: new parse advice, new scan advice.
        board.parsed(vec![Advice::serious("bad key".to_owned(), Where::Words)]);
        board.scanned(Vec::new());

        let still: Vec<String> = board.all().map(ToString::to_string).collect();
        assert!(
            still.iter().any(|one| one.contains("no hotkey")),
            "{still:?}"
        );
        assert!(
            still.iter().any(|one| one.contains("sixteen threads")),
            "{still:?}"
        );
    }

    /// The engine's running commentary is one line per subject -- the latest
    /// -- and it ends with the session. The ring this replaces showed the
    /// streaming pace once per session ever started.
    #[test]
    fn commentary_is_one_line_per_subject_and_ends_with_the_session() {
        let mut state = fresh();
        for turn in 0..5_u32 {
            state.saw(
                Event::Commentary {
                    about: Commentary::StreamingPace,
                    line: Some(Advice::note(format!("pace {turn}"), Where::Recognition)),
                },
                Instant::now(),
            );
        }
        let shown: Vec<String> = state.advice.all().map(ToString::to_string).collect();
        assert_eq!(shown.len(), 1, "{shown:?}");
        assert!(
            shown[0].contains("pace 4"),
            "the latest line, not the first: {shown:?}"
        );

        // A second subject is its own line, and withdrawing it takes only it.
        state.saw(
            Event::Commentary {
                about: Commentary::StreamingBacklog,
                line: Some(Advice::note("three behind".to_owned(), Where::Voice)),
            },
            Instant::now(),
        );
        assert_eq!(state.advice.all().count(), 2);
        state.saw(
            Event::Commentary {
                about: Commentary::StreamingBacklog,
                line: None,
            },
            Instant::now(),
        );
        let shown: Vec<String> = state.advice.all().map(ToString::to_string).collect();
        assert_eq!(shown.len(), 1, "{shown:?}");
        assert!(shown[0].contains("pace 4"), "{shown:?}");

        state.rested();
        assert!(
            state.advice.all().next().is_none(),
            "last session's commentary survived into the next"
        );
    }

    /// The history pairs what was heard with what was said -- both carried
    /// by the one event, so two phrases recognised before either is composed
    /// cannot swap rows -- newest first, appears the moment the words are
    /// ready, and never grows without bound.
    #[test]
    fn a_row_appears_when_the_words_are_ready_and_stays_bounded() {
        let mut state = fresh();
        state.saw(
            Event::Composed {
                text: "what will be said".to_owned(),
                language: SpokenLanguage::new(Language::English),
                source: Source::Microphone,
                heard: "what was heard".to_owned(),
            },
            Instant::now(),
        );
        let newest = state.history.first().expect("one utterance");
        assert_eq!(newest.heard.as_str(), "what was heard");
        assert_eq!(newest.said.as_str(), "what will be said");
        assert!(newest.pending, "the voice has not spoken yet");

        for _more in 0..(REMEMBERED * 2) {
            state.saw(
                Event::Composed {
                    text: "again".to_owned(),
                    language: SpokenLanguage::new(Language::English),
                    source: Source::Typed,
                    heard: "again".to_owned(),
                },
                Instant::now(),
            );
        }
        assert_eq!(
            state.history.len(),
            REMEMBERED,
            "the history grew unbounded"
        );
    }

    /// The voice fills the row in: how long it took, and the text as it was
    /// actually said (a review may have edited it). Rows are a queue, so the
    /// oldest waiting one is the one spoken.
    #[test]
    fn the_voice_fills_in_the_oldest_waiting_row() {
        let mut state = fresh();
        for text in ["first", "second"] {
            state.saw(
                Event::Composed {
                    text: text.to_owned(),
                    language: SpokenLanguage::new(Language::English),
                    source: Source::Typed,
                    heard: text.to_owned(),
                },
                Instant::now(),
            );
        }
        state.saw(
            Event::Spoke {
                text: "first, edited".to_owned(),
                language: SpokenLanguage::new(Language::English),
                source: Source::Typed,
                latency: std::time::Duration::from_millis(1_840),
            },
            Instant::now(),
        );
        let oldest = state.history.last().expect("two rows");
        assert_eq!(oldest.said.as_str(), "first, edited");
        assert_eq!(oldest.status.as_str(), "spoken after 1.8 s");
        assert!(!oldest.pending);
        let newest = state.history.first().expect("two rows");
        assert!(newest.pending, "the second is still waiting");

        // And a sentence the voice gave up on says so in its row.
        state.saw(
            Event::NotSaid {
                stage: Stage::Speak,
                text: "second".to_owned(),
                why: "stopped part way through".to_owned(),
            },
            Instant::now(),
        );
        let newest = state.history.first().expect("two rows");
        assert!(
            newest.status.as_str().contains("stopped part way"),
            "{}",
            newest.status
        );
        assert!(!newest.pending);
    }
}
