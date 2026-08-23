//! What holds the window, the tray and the engine together.
//!
//! # The window does not own the app
//!
//! The tray does. Closing the settings window hides it; the graph keeps
//! running and the icon stays in the notification area, because somebody using
//! this app is talking to another person and the window is where they set it
//! up, not where they use it.
//!
//! # Settings are applied, not live
//!
//! Pressing Save writes the file, re-reads it, rebuilds the plan and — if the
//! graph is running — stops and starts it. That is deliberate: half the
//! settings name a model that has to be loaded, and a change that took effect
//! for the voice but not for the recogniser would be a mode nobody chose.
//!
//! # State first, window second
//!
//! [`state::ShellState`] holds everything shown and applies every engine
//! event as a plain state transition, so the interesting behaviour is unit
//! tested; the window is painted from that state by the two functions in
//! [`render`], whose module doc is the contract for who may write a
//! property. The worker threads all run through one [`jobs::Job`] shape,
//! because the third hand-rolled copy of that pattern was the one that
//! forgot to handle its thread dying.

// The crate-level lints are relaxed for the generated Slint module alone --
// see this crate's Cargo.toml. Hand-written code holds the workspace line.
#![warn(clippy::pedantic, clippy::nursery, clippy::wildcard_enum_match_arm)]
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;
use std::time::{Duration, Instant};

use slint::{ComponentHandle as _, Model as _};
use voice2tts_core::advice::Advice;
use voice2tts_core::language::Heard;
use voice2tts_core::plan::Plan;
use voice2tts_core::settings::RawSettings;
use voice2tts_core::substitutions::Rule;
use voice2tts_engine::assemble;
use voice2tts_engine::configuration;
use voice2tts_engine::events::{Source, Ticket};
use voice2tts_engine::places::Places;
use voice2tts_engine::session::Running;
use voice2tts_engine::stages::Verdict;
use voice2tts_models::runtime::Onnx;

use crate::choices;
use voice2tts_engine::firstrun::{self, Step};

use crate::form::{self, Found};
use crate::keys::{Keys, Pressed};
use crate::steps;
use crate::{MainWindow, ModelKind, Tray};

mod jobs;
mod render;
mod state;

use jobs::{Job, Polled};
use state::ShellState;

/// Whether the window is shown at startup.
///
/// An enum rather than a bool, because `run(places, true)` at a call site says
/// nothing at all about which way round it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hidden {
    /// Show the window. What a person double-clicking expects.
    No,
    /// Straight to the notification area, listening. What `--hidden` and the
    /// autostart entry ask for.
    Yes,
}

/// How often the window catches up with the engine.
///
/// Ten times a second. Fast enough that the status light tracks speech, slow
/// enough that a window nobody is looking at costs nothing. The engine never
/// waits on this — see [`Running::news`], which does not block.
const TICK: Duration = Duration::from_millis(100);

/// Why the window could not be opened at all.
#[derive(Debug, thiserror::Error)]
pub enum UiFault {
    /// The settings file exists and cannot be used.
    #[error(transparent)]
    Settings(#[from] configuration::SettingsFault),
    /// ONNX Runtime could not be loaded, so nothing could speak or listen.
    #[error(transparent)]
    Onnx(#[from] voice2tts_models::runtime::OnnxFault),
    /// Slint could not create a window or run its loop.
    #[error("the window could not be opened: {0}")]
    Window(String),
    /// Another copy is already running.
    ///
    /// Its own case rather than a message, because it is not a failure: it is
    /// something people do by accident all day, and the caller wants to say
    /// where the first copy is rather than print an error.
    #[error("{}", crate::startup::already_running())]
    AlreadyRunning,
}

/// The impure rim: handles, sessions and worker threads.
///
/// Everything *shown* lives in [`state::ShellState`]; what lives here is
/// what cannot be a plain value — the running graph, the registered keys,
/// the background jobs — plus the places and runtime they are built from.
struct Shell {
    places: Places,
    /// `None` on a fresh install, where nothing has been downloaded yet.
    ///
    /// The window still opens. An app that will not start until a file is
    /// present is an app whose first impression is a message about a file —
    /// which is what 0.7 gave anybody whose add-on had not arrived.
    runtime: Option<Onnx>,
    /// Everything the window shows, and every event's landing place.
    state: ShellState,
    running: Option<Running>,
    /// What the running session loaded, kept from the moment it started so
    /// that Remove can be refused for it. `None` whenever `running` is.
    started_with: Option<voice2tts_engine::downloads::InUse>,
    /// A loopback test running on a worker thread.
    ///
    /// On a thread because it opens two devices and plays for a second, and a
    /// window that freezes while it does is a window nobody presses twice.
    checking: Job<voice2tts_audio::loopback::Proof>,
    /// An update check running on a worker thread.
    asking: Job<String>,
    /// A first-run download running on a worker thread.
    setting_up: Job<Step>,
    /// One Models-page fetch running on a worker thread. One at a time: two
    /// downloads racing for the disk and the same progress line is not a
    /// feature anybody asked for.
    fetching: Job<Step>,
    /// Asking the three sources what they publish.
    asking_published: Job<(voice2tts_engine::downloads::Published, Vec<String>)>,
    /// The three global keys, held so they stay registered.
    ///
    /// `None` on a desktop that would not give us any — a state the window
    /// says out loud rather than one where push-to-talk silently does nothing.
    keys: Option<Keys>,
}

impl Shell {
    /// Read everything off the disk and work out what the app would do.
    fn open(places: Places) -> Result<Self, UiFault> {
        let (saved, settings, parse_advice) = configuration::read(&places.settings())?;
        // The startup ceremony -- espeak's data, then the runtime -- happens
        // before any stage thread exists, which is the whole requirement.
        // Not `?` on the runtime: one that is not here yet is a first run,
        // not a failure, and the window is where somebody finds that out.
        let (booted, boot_advice) = assemble::boot(&places);
        let runtime = booted.as_ref().ok().copied();
        let (found, device_advice) = look(&places, runtime, &saved);
        let mut scan_advice = Vec::new();
        let plan = runtime.map(|held| {
            let (planned, scanned) = assemble::plan_for(&places, &settings, held, None);
            scan_advice = scanned;
            planned
        });
        let missing = firstrun::missing(
            &places,
            &booted,
            found.voices.len(),
            found.models.len(),
            settings.model(),
        );

        let mut state =
            ShellState::new(saved, settings, parse_advice, found, plan, missing);
        state.advice.booted(boot_advice);
        state.advice.scanned(scan_advice);
        state.advice.devices_listed(device_advice);
        state.refresh_models(&places);
        Ok(Self {
            state,
            places,
            runtime,
            running: None,
            started_with: None,
            checking: Job::named("voice2tts-loopback"),
            asking: Job::named("voice2tts-update"),
            setting_up: Job::named("voice2tts-setup"),
            fetching: Job::named("voice2tts-fetch"),
            asking_published: Job::named("voice2tts-published"),
            keys: None,
        })
    }

    /// Register the three global keys, replacing whatever was registered.
    ///
    /// Called at startup and after every save, because a key that was changed
    /// and not re-registered is a key the window shows and the desktop has
    /// never heard of.
    fn rebind(&mut self) {
        // Dropped FIRST. The old registration owns the combination, and
        // registering the same one twice is a failure on every platform.
        self.keys = None;
        let (keys, advice) = Keys::bind(
            self.state.settings.talk_key(),
            self.state.settings.clipboard_key(),
            self.state.settings.stop_key(),
        );
        self.keys = keys;
        self.state.advice.bound(advice);
    }

    /// Act on whatever the global keys have done.
    /// Whether anything happened: a key that changed the notice is a key
    /// that needs a paint, and the first version left "press Start first"
    /// unpainted until something else moved.
    fn keys_since(&mut self) -> bool {
        let Some(keys) = self.keys.as_ref() else {
            return false;
        };
        let happened = keys.since();
        let moved = !happened.is_empty();
        for one in happened {
            match one {
                // The flag, not a message. See `Shared::hold`: a level cannot
                // be missed the way an event can, and a missed key-down would
                // be a recording that never starts and never explains itself.
                Pressed::TalkDown => {
                    if let Some(running) = self.running.as_ref() {
                        running.hold(true);
                    }
                }
                Pressed::TalkUp => {
                    if let Some(running) = self.running.as_ref() {
                        running.hold(false);
                    }
                }
                Pressed::Clipboard => self.say_clipboard(),
                Pressed::Stop => {
                    if let Some(running) = self.running.as_ref() {
                        running.hush();
                    }
                }
            }
        }
        moved
    }

    /// Rebuild the plan from whatever is on disk now.
    fn replan(&mut self) {
        let (settings, parse_advice) = self.state.saved.clone().parse();
        self.state.settings = settings;
        self.state.advice.parsed(parse_advice);
        let mut scan_advice = Vec::new();
        self.state.plan = self.runtime.map(|held| {
            let (planned, scanned) =
                assemble::plan_for(&self.places, &self.state.settings, held, None);
            scan_advice = scanned;
            planned
        });
        self.state.advice.scanned(scan_advice);
    }

    /// Choose the voice the first run just downloaded.
    ///
    /// Only when nothing was chosen. Downloading a voice and then leaving the
    /// settings saying "no voice is chosen" would be the app doing the work and
    /// then telling somebody it had not — and choosing over an existing answer
    /// would be the opposite mistake, which is the one 0.7 made.
    ///
    /// Saved, not merely set: a first run that is undone by closing the window
    /// is a first run somebody does twice.
    ///
    /// *Which* voice is the engine's answer, carried on [`Step::Ready`] —
    /// this method only applies it. The window used to pick the first voice
    /// in its own list, which happened to agree and had no reason to keep
    /// agreeing.
    fn chose_the_voice_it_fetched(&mut self, fetched: Option<String>) {
        if self.state.editing.voice.is_some() {
            return;
        }
        let Some(key) = fetched else {
            return;
        };
        self.state.editing.voice = Some(key);
        self.state.saved.voice = self.state.editing.voice.clone();
        if let Err(why) = configuration::save(&self.places.settings(), &self.state.saved) {
            self.state.failed(why.to_string());
        }
    }

    /// Work out again what a fresh install is still missing.
    ///
    /// Called where the answer can have changed: after a download, after a
    /// refresh, and after Save. Not from `render`, which runs ten times a
    /// second — see the field.
    fn look_again(&mut self) {
        // The cached runtime stands in for a fresh load when it is already
        // here; when it is not, loading is the only way to distinguish "not
        // here yet" from "here and will not load", and `missing` needs that
        // difference to name the right fix.
        let booted = match self.runtime {
            Some(held) => Ok(held),
            None => Onnx::load(Some(self.places.root())),
        };
        self.state.missing = firstrun::missing(
            &self.places,
            &booted,
            self.state.found.voices.len(),
            self.state.found.models.len(),
            self.state.settings.model(),
        );
    }

    /// Fetch everything a fresh install needs, on a worker thread.
    fn set_up(&mut self) {
        if self.setting_up.is_running() {
            return;
        }
        let places = self.places.clone();
        let speaks = self.state.settings.heard().language();
        let model = self.state.settings.model().to_owned();
        let started = self.setting_up.start(move |told| {
            firstrun::fetch_everything(&places, speaks, &model, &|step| {
                // Nobody left to tell is not a failure: the window closed.
                let _said = told.send(step);
            });
        });
        match started {
            Ok(()) => self.state.progress = String::from("Starting…"),
            Err(why) => {
                self.state.progress = format!("Setting up could not start: {why}");
                self.state.failed(self.state.progress.clone());
            }
        }
    }

    /// Take whatever the first-run thread has said.
    ///
    /// Takes the window because a finished first run changes the *file* side
    /// of the form — new voices and models to list, and the voice that was
    /// chosen — and `form::show` is the sanctioned writer for that. Without
    /// the repaint the pickers stayed empty until the app was restarted: the
    /// lists had been rebuilt in the state and nothing had told the window.
    fn setup_moved(&mut self, window: &MainWindow) -> bool {
        let mut moved = false;
        let mut finished = false;
        let mut fetched_voice = None;
        loop {
            match self.setting_up.poll() {
                Polled::Idle | Polled::Running => break,
                Polled::Got(step) => {
                    self.state.progress = steps::describe(&step);
                    moved = true;
                    match step {
                        Step::Ready {
                            fetched_voice: chose,
                        } => {
                            finished = true;
                            fetched_voice = chose;
                        }
                        Step::Stopped(why) => {
                            finished = true;
                            self.state.failed(format!("Setting up stopped: {why}"));
                        }
                        Step::Fetching(_) | Step::Progress { .. } => {}
                    }
                    // A terminal step ends the poll. The worker exits right
                    // after sending it, and one more poll would read that
                    // exit as a death -- overwriting "Everything is here"
                    // with "stopped without an answer".
                    if finished {
                        break;
                    }
                }
                // The worker died mid-download. Without this arm the window
                // said "Fetching…" with the button disabled, forever.
                Polled::Died => {
                    self.state.progress =
                        String::from("Setting up stopped without an answer.");
                    self.state.failed(self.state.progress.clone());
                    moved = true;
                    break;
                }
            }
        }
        if finished {
            self.setting_up.done();
            // Whatever was typed into the form while the download ran is
            // kept: read it against the lists the window currently shows,
            // before those lists change under it.
            form::read(window, &self.state.found, &mut self.state.editing);
            // Everything is here now, so the runtime loads, the voices prove
            // and the plan can be worked out. One reload rather than a special
            // case in each of them.
            self.runtime = Onnx::load(Some(self.places.root())).ok();
            let (found, device_advice) =
                look(&self.places, self.runtime, &self.state.editing);
            self.state.found = found;
            self.state.advice.devices_listed(device_advice);
            self.state.cables = cables_among(&self.state.found);
            self.chose_the_voice_it_fetched(fetched_voice);
            self.replan();
            self.look_again();
            self.state.refresh_models(&self.places);
            // The pickers are filled from `found`, and only `form::show`
            // fills them. This is the line whose absence left them blank.
            form::show(window, &self.state.editing, &self.state.found);
        }
        moved
    }

    /// Ask the three sources what they publish.
    ///
    /// Only on a press. The available list is the one thing on the Models
    /// page that needs the network even to *show*, and a tab that phoned
    /// home when opened would be a tab somebody learns not to open.
    fn check_published(&mut self) {
        if self.asking_published.is_running() {
            return;
        }
        let started = self.asking_published.start(|told| {
            let _said = told.send(voice2tts_engine::downloads::Published::ask());
        });
        match started {
            Ok(()) => self.state.published_status = String::from("Asking…"),
            Err(why) => {
                self.state.published_status =
                    format!("The check could not be started: {why}");
                self.state.failed(self.state.published_status.clone());
            }
        }
    }

    /// Take the published lists, if they have arrived.
    fn published_answered(&mut self) -> bool {
        match self.asking_published.poll() {
            Polled::Idle | Polled::Running => false,
            Polled::Got((published, trouble)) => {
                self.state.published_status = if trouble.is_empty() {
                    String::new()
                } else {
                    trouble.join(" ")
                };
                self.state.published = Some(published);
                self.state.refresh_models(&self.places);
                self.asking_published.done();
                true
            }
            Polled::Died => {
                self.state.published_status =
                    String::from("The check stopped without an answer.");
                self.state.failed(self.state.published_status.clone());
                true
            }
        }
    }

    /// Remove one installed thing from the Models page.
    ///
    /// Immediate, on the row's button: the engine deletes exactly that
    /// thing's files and nothing else -- and refuses what the running
    /// session holds, which is its rule, not this window's -- and anything
    /// removed can be fetched again from the list below.
    fn remove_model(&mut self, kind: ModelKind, key: &str, window: &MainWindow) {
        let kind = match kind {
            ModelKind::Recogniser => voice2tts_engine::downloads::Kind::Recogniser,
            ModelKind::Voice => voice2tts_engine::downloads::Kind::Voice,
            ModelKind::Pair => voice2tts_engine::downloads::Kind::Translation,
        };
        let in_use = self
            .running
            .as_ref()
            .and(self.started_with.as_ref())
            .cloned()
            .unwrap_or_else(voice2tts_engine::downloads::InUse::nothing);
        match voice2tts_engine::downloads::remove(&self.places, kind, key, &in_use) {
            Ok(()) => self.state.fetch_progress = format!("Removed {key}."),
            Err(why) => {
                self.state.fetch_progress.clone_from(&why);
                self.state.failed(why);
            }
        }
        // The same reload a finished fetch does: the pickers, the plan and
        // the page all change with the disk.
        form::read(window, &self.state.found, &mut self.state.editing);
        let (found, device_advice) = look(&self.places, self.runtime, &self.state.editing);
        self.state.found = found;
        self.state.advice.devices_listed(device_advice);
        self.state.cables = cables_among(&self.state.found);
        self.replan();
        self.look_again();
        self.state.refresh_models(&self.places);
        form::show(window, &self.state.editing, &self.state.found);
    }

    /// Fetch one thing from the Models page, on a worker thread.
    fn fetch_model(&mut self, kind: ModelKind, key: &str) {
        if self.fetching.is_running() {
            return;
        }
        let Some(runtime) = self.runtime else {
            // Nothing can be proved without the runtime, and proving is the
            // point. The first-run panel is the way in.
            self.state.fetch_progress =
                String::from("Download what is missing first — see the panel below.");
            return;
        };
        let kind = match kind {
            ModelKind::Recogniser => voice2tts_engine::downloads::Kind::Recogniser,
            ModelKind::Voice => voice2tts_engine::downloads::Kind::Voice,
            ModelKind::Pair => voice2tts_engine::downloads::Kind::Translation,
        };
        let places = self.places.clone();
        let key = key.to_owned();
        let published = self.state.published.clone().unwrap_or_default();
        let started = self.fetching.start(move |told| {
            voice2tts_engine::downloads::fetch(
                &places,
                runtime,
                kind,
                &key,
                &published,
                &|step| {
                    // Nobody left to tell is not a failure: the window closed.
                    let _said = told.send(step);
                },
            );
        });
        match started {
            Ok(()) => self.state.fetch_progress = String::from("Starting…"),
            Err(why) => {
                self.state.fetch_progress =
                    format!("The fetch could not be started: {why}");
                self.state.failed(self.state.fetch_progress.clone());
            }
        }
    }

    /// Take whatever the Models-page fetch has said.
    ///
    /// Takes the window for the same reason `setup_moved` does: a finished
    /// fetch changes what the pickers can list.
    fn fetch_moved(&mut self, window: &MainWindow) -> bool {
        let mut moved = false;
        let mut finished = false;
        let mut fetched_voice = None;
        loop {
            match self.fetching.poll() {
                Polled::Idle | Polled::Running => break,
                Polled::Got(step) => {
                    self.state.fetch_progress = steps::describe_fetch(&step);
                    moved = true;
                    match step {
                        Step::Ready {
                            fetched_voice: chose,
                        } => {
                            finished = true;
                            fetched_voice = chose;
                        }
                        Step::Stopped(why) => {
                            finished = true;
                            self.state.failed(format!("The fetch stopped: {why}"));
                        }
                        Step::Fetching(_) | Step::Progress { .. } => {}
                    }
                    // Same as `setup_moved`: the terminal step ends the poll
                    // before the worker's exit can be read as a death.
                    if finished {
                        break;
                    }
                }
                Polled::Died => {
                    self.state.fetch_progress =
                        String::from("The fetch stopped without an answer.");
                    self.state.failed(self.state.fetch_progress.clone());
                    moved = true;
                    break;
                }
            }
        }
        if finished {
            self.fetching.done();
            form::read(window, &self.state.found, &mut self.state.editing);
            let (found, device_advice) =
                look(&self.places, self.runtime, &self.state.editing);
            self.state.found = found;
            self.state.advice.devices_listed(device_advice);
            self.state.cables = cables_among(&self.state.found);
            self.chose_the_voice_it_fetched(fetched_voice);
            self.replan();
            self.look_again();
            self.state.refresh_models(&self.places);
            form::show(window, &self.state.editing, &self.state.found);
        }
        moved
    }

    /// Start the graph, or say why it cannot start.
    fn start(&mut self) {
        if self.running.is_some() {
            return;
        }
        let (Some(runtime), Some(plan)) = (self.runtime, self.state.plan.as_ref()) else {
            self.state.notice =
                String::from("There is nothing installed to run yet — see below.");
            return;
        };
        match assemble::session_for(&self.places, &self.state.settings, plan, runtime) {
            Ok((session, advice)) => {
                self.state.advice.session_built(advice);
                self.state.notice.clear();
                self.started_with = Some(voice2tts_engine::downloads::InUse::of(
                    &self.state.settings,
                    plan,
                ));
                self.running = Some(session.start());
            }
            Err(why) => {
                // Shown in the window rather than only logged. A Start button
                // that does nothing is the shape of 0.7's worst bugs.
                self.state.failed(why.to_string());
                tracing::error!(%why, "the graph could not be started");
            }
        }
    }

    /// Cut the sentence being spoken; the next one follows.
    fn hush(&mut self) {
        match self.running.as_ref() {
            Some(running) => running.hush(),
            None => self.state.notice = String::from("Nothing is running."),
        }
    }

    /// Cut the sentence being spoken and drop everything waiting behind it.
    ///
    /// The graph keeps running. Each dropped item is reported as not said by
    /// the stage that drops it, so the history shows what was thrown away.
    fn discard(&mut self) {
        match self.running.as_ref() {
            Some(running) => {
                running.discard();
                self.state.notice = String::from("Dropped what was waiting.");
            }
            None => self.state.notice = String::from("Nothing is running."),
        }
    }

    /// Stop the graph and wait for it.
    fn stop(&mut self) {
        self.started_with = None;
        if let Some(running) = self.running.take() {
            // Said while stopping -- the review reporting its on-screen
            // utterance as not said, mostly. Fed through the same transition
            // as live events, so the history and the modal are handled by
            // the one function that knows how.
            let now = Instant::now();
            for last in running.stop() {
                self.state.saw(last, now);
            }
        }
        self.state.review = None;
        self.state.rested();
    }

    /// Feed everything the stages have said into the state.
    ///
    /// Returns whether anything changed, so a quiet second costs one channel
    /// poll rather than a full re-render. No window in sight: the paint
    /// happens afterwards, from the state, in `render`.
    fn catch_up(&mut self) -> bool {
        let Some(running) = self.running.as_ref() else {
            return false;
        };
        let news = running.news();
        if news.is_empty() {
            return false;
        }
        let now = Instant::now();
        for one in news {
            self.state.saw(one, now);
        }
        true
    }

    /// Save the form, re-read it, and put the graph back the way it was.
    ///
    /// Saved **then** re-read, rather than trusting what was in the form:
    /// what runs is what is in the file, so if those two ever differ the file
    /// wins and the difference is visible rather than hidden in memory.
    fn apply(&mut self, window: &MainWindow) {
        form::read(window, &self.state.found, &mut self.state.editing);
        if let Err(why) = configuration::save(&self.places.settings(), &self.state.editing)
        {
            // A Save button that quietly did nothing is worse than no Save
            // button. Shown, and the form keeps what was typed.
            self.state.failed(why.to_string());
            tracing::error!(%why, "the settings could not be saved");
            self.render(window);
            return;
        }

        // Autostart is not in the settings file: it lives in the registry or in
        // `~/.config/autostart`, and the file would only be a second copy of an
        // answer the system already has. Applied here, on Save, like the rest.
        let wanted = window.get_start_with_desktop();
        if wanted != crate::startup::starts_with_desktop() {
            self.state.advice.startup_applied(
                crate::startup::start_with_desktop(wanted)
                    .into_iter()
                    .collect(),
            );
        }

        self.state.saved = self.state.editing.clone();
        self.state.notice.clear();
        self.replan();
        // After `replan`, so the keys registered are the ones in the file that
        // was just written rather than the ones from before it.
        self.rebind();

        // Stopped and started, not adjusted. Half these settings name a model
        // that has to be loaded, and a change that reached the voice but not
        // the recogniser would be a mode nobody chose.
        if self.running.is_some() {
            self.stop();
            self.start();
        }

        self.look_again();
        form::show(window, &self.state.editing, &self.state.found);
        self.render(window);
    }

    /// Say something that was typed, pasted or said before.
    ///
    /// [`Heard`], not `Spoken`: this is text going IN, and the composer will
    /// translate it exactly as it would speech. That is the whole reason the
    /// typed path joins the graph at the composer — 0.7's typed text went
    /// straight to the voice and quietly skipped translation and every rule.
    fn say(&mut self, text: &str, source: Source) {
        if text.trim().is_empty() {
            return;
        }
        let Some(running) = self.running.as_ref() else {
            self.state.notice = String::from("Nothing is running — press Start first.");
            return;
        };
        let language: Heard = self.state.settings.heard();
        match running.say(text, language, source) {
            Ok(()) => self.state.notice.clear(),
            // Handed back rather than dropped, so the words are still on
            // screen and somebody can press the button again.
            Err(back) => {
                self.state.notice = format!("The engine is busy; \"{back}\" was not said.");
            }
        }
    }

    /// Say whatever is on the clipboard.
    fn say_clipboard(&mut self) {
        match crate::clipboard::read() {
            crate::clipboard::Copied::Text(text) => self.say(&text, Source::Clipboard),
            // An empty clipboard and a busy one are different, and only one of
            // them is worth trying again. 0.7 reported both as silence.
            nothing @ (crate::clipboard::Copied::Nothing
            | crate::clipboard::Copied::Unavailable(_)) => {
                self.state.notice = nothing.describe();
            }
        }
    }

    /// Answer the review that is on screen.
    ///
    /// The ticket comes from the event, never from a counter here: an answer
    /// that names the wrong review is one the stage will ignore, and that is
    /// exactly the outcome wanted if this and the graph have come apart.
    fn decide(&mut self, make: impl FnOnce(Ticket) -> Verdict) {
        let Some(review) = self.state.review.take() else {
            return;
        };
        let ticket = review.ticket;
        let Some(running) = self.running.as_ref() else {
            return;
        };
        match running.decide(make(ticket)) {
            voice2tts_engine::session::Decided::Taken => {}
            voice2tts_engine::session::Decided::Busy => {
                self.state.notice = String::from(
                    "The last answer is still being read; try again in a moment.",
                );
            }
            voice2tts_engine::session::Decided::NobodyReviewing => {
                self.state.notice = String::from("That review had already closed.");
            }
        }
    }

    /// Write the bug report, put it on the clipboard, and open a new issue
    /// with it.
    ///
    /// `happened` is the sentence the modal was showing, when the report is
    /// for one; it goes first, because it is the one line the person would
    /// otherwise have to retype. The three outcomes — file, clipboard,
    /// browser — are each attempted and each reported, so a browser that
    /// will not open still leaves the file written and the clipboard full.
    ///
    /// # What it does not carry
    ///
    /// Anything anybody said. The history is the most useful thing in the app
    /// and the most private, and a support file that quietly carries a day of
    /// somebody's conversations is a file nobody should be asked to attach.
    /// The count is here; the words are not.
    fn report(&mut self, happened: Option<&str>) {
        let report = self.report_text(happened);
        let mut said: Vec<String> = Vec::new();

        let at = self.places.root().join("report.txt");
        match std::fs::write(&at, &report) {
            Ok(()) => said.push(format!("Wrote {}", at.display())),
            Err(why) => {
                tracing::error!(%why, "the report could not be written");
                said.push(format!("{} could not be written: {why}", at.display()));
            }
        }

        match crate::clipboard::write(report.clone()) {
            Ok(()) => said.push(String::from("copied it to the clipboard")),
            Err(why) => said.push(format!("could not copy it to the clipboard: {why}")),
        }

        // The first line of what happened, kept short enough to be a title.
        let title: String = happened.and_then(|text| text.lines().next()).map_or_else(
            || String::from("Bug report from Voice2TTS"),
            |line| format!("Bug: {}", line.chars().take(80).collect::<String>()),
        );
        let url = crate::report::issue_url(&title, &report);
        match open(std::ffi::OsStr::new(&url)) {
            Ok(()) if crate::report::carries_the_report(&url) => {
                said.push(String::from("opened a new GitHub issue with it filled in"));
            }
            Ok(()) => said.push(String::from(
                "opened a new GitHub issue — paste the report into it",
            )),
            Err(why) => {
                tracing::warn!(%why, "the browser could not be opened");
                said.push(format!(
                    "could not open the browser ({why}) — the issue form is at {}",
                    crate::report::ISSUES
                ));
            }
        }
        self.state.notice = format!("{}.", said.join("; "));
    }

    /// Everything somebody would have to ask for in a bug report, as text.
    fn report_text(&self, happened: Option<&str>) -> String {
        let mut report = String::new();
        report.push_str("Voice2TTS ");
        report.push_str(env!("CARGO_PKG_VERSION"));
        report.push_str("\n\n");

        report.push_str("What happened\n-------------\n");
        report.push_str(
            happened.unwrap_or("Nothing in particular — written from the Advanced page."),
        );
        report.push_str("\n\n");

        report.push_str("What the app would do\n---------------------\n");
        match self.state.plan.as_ref() {
            Some(plan) => {
                for line in plan.describe() {
                    report.push_str(&line);
                    report.push('\n');
                }
            }
            None => report.push_str("Nothing is installed yet.\n"),
        }
        report.push('\n');

        report.push_str("What is wrong with it\n---------------------\n");
        let mut said_anything = false;
        let plan_advice: &[Advice] = self.state.plan.as_ref().map_or(&[], Plan::advice);
        for one in self.state.advice.all().chain(plan_advice) {
            let tag = if one.is_serious() { "problem" } else { "note" };
            let _written = writeln!(report, "{tag}: {one}");
            said_anything = true;
        }
        if !said_anything {
            report.push_str("Nothing.\n");
        }
        report.push('\n');

        report.push_str("Settings\n--------\n");
        report.push_str(&written(&self.state.saved));
        report.push('\n');

        report.push_str("This machine\n------------\n");
        let _written = write!(
            report,
            "microphones: {}\noutputs: {}\nvoices that load: {}\nrecognition models: {}\n\
             threads available: {}\nutterances this session: {}\n",
            self.state.found.microphones.len(),
            self.state.found.speakers.len(),
            self.state.found.voices.len(),
            self.state.found.models.len(),
            std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
            self.state.history.len(),
        );
        report
    }

    /// Start a loopback test of the best cable this machine has.
    ///
    /// Nothing happens twice: a test already running is left to finish. It
    /// takes about a second and a half, and starting a second one would open
    /// the same two devices again and measure the first one's tone.
    fn check_cable(&mut self) {
        if self.checking.is_running() {
            return;
        }
        let Some(cable) = self.state.cables.first() else {
            return;
        };
        let Some(heard_on) = cable.heard_on() else {
            // A render-only device. `describe` already says so, and there is
            // nothing to listen on.
            self.state.proof = cable.describe();
            return;
        };
        let speak_into = cable.speak_into().to_owned();
        let listen_on = heard_on.to_owned();
        let started = self.checking.start(move |finished| {
            let found = voice2tts_audio::loopback::prove_named(&speak_into, &listen_on);
            // Nobody left to tell is not a failure: the window closed.
            let _told = finished.send(found);
        });
        match started {
            Ok(()) => self.state.proof = String::new(),
            Err(why) => self.state.proof = format!("The test could not be started: {why}"),
        }
    }

    /// Ask whether there is a newer release, on a worker thread.
    ///
    /// Only when asked. An app that phones home on its own, on a machine
    /// somebody uses to talk to other people, is an app that should have asked
    /// first — and the answer is never urgent.
    fn check_updates(&mut self) {
        if self.asking.is_running() {
            return;
        }
        let running = match voice2tts_core::version::Version::running() {
            Ok(running) => running,
            Err(why) => {
                self.state.release = why.to_string();
                return;
            }
        };
        let started = self.asking.start(move |told| {
            let platform = voice2tts_fetch::update::Platform::here();
            let found = voice2tts_fetch::update::check(running, &platform);
            let _said = told.send(found.describe());
        });
        match started {
            Ok(()) => self.state.release = String::new(),
            Err(why) => {
                self.state.release = format!("The check could not be started: {why}");
            }
        }
    }

    /// Take the update answer, if it has arrived.
    fn update_answered(&mut self) -> bool {
        match self.asking.poll() {
            Polled::Idle | Polled::Running => false,
            Polled::Got(said) => {
                self.state.release = said;
                self.asking.done();
                true
            }
            Polled::Died => {
                self.state.release = String::from("The check stopped without an answer.");
                true
            }
        }
    }

    /// Take the loopback result, if it has arrived.
    ///
    /// Returns whether anything changed, so a window with no test running
    /// costs one `try_recv` per tick.
    fn check_finished(&mut self) -> bool {
        match self.checking.poll() {
            Polled::Idle | Polled::Running => false,
            Polled::Got(found) => {
                self.state.proof = found.describe();
                self.checking.done();
                true
            }
            // The thread died without answering. Said out loud rather than
            // leaving the button disabled for ever.
            Polled::Died => {
                self.state.proof = String::from("The test stopped without an answer.");
                true
            }
        }
    }
}

/// What is installed, looked at rather than assumed.
///
/// Voices are **proved**: only the ones that loaded are offered as present.
/// Offering a voice that is there and broken is how 0.7 came to speak silence.
///
/// `chosen` is what the settings already name, and whatever it names that this
/// machine does not have is added to the list, marked. See
/// [`crate::form::Offered`] — dropping it instead would silently replace
/// somebody's microphone with whichever one sorted first.
fn look(
    places: &Places,
    runtime: Option<Onnx>,
    chosen: &RawSettings,
) -> (Found, Vec<Advice>) {
    let mut advice = Vec::new();
    let mut present: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    for (direction, into) in [
        (voice2tts_audio::devices::Direction::Input, 0_usize),
        (voice2tts_audio::devices::Direction::Output, 1),
    ] {
        match voice2tts_audio::devices::Devices::list(direction) {
            Ok(devices) => {
                let names = devices.present().iter().map(|one| one.name().to_owned());
                if let Some(slot) = present.get_mut(into) {
                    slot.extend(names);
                }
            }
            // A machine with no sound card is a machine somebody can still
            // configure. The list stays empty -- and the window says why,
            // because an empty device picker with no explanation reads as a
            // broken app rather than a broken driver.
            Err(why) => {
                tracing::warn!(%why, ?direction, "no devices could be listed");
                advice.push(Advice::serious(
                    format!("No {direction} devices could be listed: {why}"),
                    voice2tts_core::advice::Where::Audio,
                ));
            }
        }
    }
    let [microphones, speakers] = present;

    // With no runtime there is nothing to prove a voice with, so none are
    // offered. That is the honest answer on a fresh install: the window says
    // what is missing rather than listing voices it cannot load.
    // The scan's own advice -- a voice directory that would not read, a
    // config that is not a config -- goes out with the device advice rather
    // than being dropped on the floor, which is where it went before.
    let (catalogue, scanned) = voice2tts_models::voices::Catalogue::scan(&places.voices());
    advice.extend(scanned);
    let voices: Vec<String> = runtime.map_or_else(Vec::new, |held| {
        catalogue
            .installed()
            .iter()
            .filter(|one| {
                matches!(
                    voice2tts_models::synth::prove(one, held),
                    voice2tts_core::plan::Speakable::Yes
                )
            })
            .map(|one| one.key().to_owned())
            .collect()
    });

    let mut models: Vec<String> = std::fs::read_dir(places.models())
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    models.sort();

    (
        Found::new(
            form::including(microphones, chosen.microphone.as_deref()),
            form::including(speakers, chosen.speaker.as_deref()),
            form::including(voices, chosen.voice.as_deref()),
            form::including(models, chosen.model.as_deref()),
        ),
        advice,
    )
}

/// Every virtual cable these devices offer.
///
/// `core` decides what a cable is; this only hands it the names. That is what
/// keeps the rule testable on a machine with no sound card — 0.7's equivalent
/// needed the hardware to run at all.
fn cables_among(found: &Found) -> Vec<voice2tts_core::cable::Cable> {
    let outputs: Vec<String> = found
        .speakers
        .iter()
        .map(|one| one.name().to_owned())
        .collect();
    let inputs: Vec<String> = found
        .microphones
        .iter()
        .map(|one| one.name().to_owned())
        .collect();
    voice2tts_core::cable::cables(&outputs, &inputs)
}

/// The settings file as text, for comparing two of them and for the report.
///
/// A file that will not serialise says so in the text rather than coming
/// out empty: an empty Settings section in a bug report reads as "nothing
/// set", which is the opposite of what happened.
fn written(settings: &RawSettings) -> String {
    toml::to_string(settings)
        .unwrap_or_else(|why| format!("# the settings could not be written out: {why}\n"))
}

/// Open the window and run until the app is quit.
///
/// # Errors
///
/// [`UiFault`] when the settings cannot be read, the runtime will not load, or
/// the platform will not give us a window.
pub fn run(places: Places, hidden: Hidden) -> Result<(), UiFault> {
    // Claimed before anything is opened. Two copies would fight over the
    // global keys, the microphone and the cable, and none of that fails
    // loudly. See `crate::startup`.
    let _only = match crate::startup::OnlyOne::claim() {
        crate::startup::Claimed::Ours(lock) => Some(lock),
        crate::startup::Claimed::SomebodyElses => return Err(UiFault::AlreadyRunning),
        // A broken lock API used to be reported as "already running", which
        // stopped the app entirely on exactly the machines where the locking
        // machinery is broken. Running unguarded is the lesser wrong.
        crate::startup::Claimed::Unknowable(why) => {
            tracing::warn!(%why, "cannot tell whether another copy is running");
            None
        }
    };

    let shell = Rc::new(RefCell::new(Shell::open(places)?));
    let window = MainWindow::new().map_err(|why| UiFault::Window(why.to_string()))?;
    let tray = Tray::new().map_err(|why| UiFault::Window(why.to_string()))?;

    // Asked of the system rather than of the settings file, so a user who
    // removed the entry by hand sees it unticked. See `crate::startup`.
    window.set_start_with_desktop(crate::startup::starts_with_desktop());

    {
        let mut held = shell.borrow_mut();
        held.rebind();
        form::show(&window, &held.state.editing, &held.state.found);
        held.render(&window);
    }

    wire(&shell, &window, &tray);
    // Held on the stack for exactly as long as the event loop runs. A timer
    // dropped early stops; one leaked outlives what it updates.
    let _ticking = ticking(&shell, &window, &tray);

    // Started at login means started listening, not a window in front of
    // whatever somebody opened their machine to do. The tray icon exists
    // either way, so there is always a way back to it.
    match hidden {
        Hidden::No => window
            .show()
            .map_err(|why| UiFault::Window(why.to_string()))?,
        Hidden::Yes => {
            let mut held = shell.borrow_mut();
            held.start();
            held.render(&window);
        }
    }
    slint::run_event_loop_until_quit().map_err(|why| UiFault::Window(why.to_string()))?;
    shell.borrow_mut().stop();
    Ok(())
}

/// Everything the window and the tray can ask for.
///
/// One function rather than a method per callback, because each of these is
/// three lines and the interesting part is which state it touches — which is
/// easier to see with them side by side than spread over a file.
#[expect(
    clippy::too_many_lines,
    reason = "a list of one-line handlers; splitting it would hide the thing \
              worth seeing, which is that they are all short"
)]
fn wire(shell: &Rc<RefCell<Shell>>, window: &MainWindow, tray: &Tray) {
    // --- the engine ---------------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_start(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.start();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_hush(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.hush();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_drop_waiting(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.discard();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_stop(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.stop();
        shell.render(&window);
    });

    // --- saving -------------------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_apply(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.apply(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_revert(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        // Back to the file, not to the defaults. Undo means "forget what I
        // just typed", and a button that quietly meant "forget everything I
        // have ever set" would be the last thing anybody pressed twice.
        shell.state.editing = shell.state.saved.clone();
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    // --- speaking -----------------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_say(move |text| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.say(&text, Source::Typed);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_speak_clipboard(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.say_clipboard();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_repeat(move |at| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        // What was HEARD, not what was said: saying the translated text again
        // would send it through translation a second time. 0.7 wrote
        // `source="repeat"` into its history, which was not even one of the
        // sources its own pipeline documented.
        let again = usize::try_from(at)
            .ok()
            .and_then(|at| shell.state.history.get(at))
            .map(|one| one.heard.to_string());
        if let Some(text) = again {
            shell.say(&text, Source::Repeated);
        }
        shell.render(&window);
    });

    // --- reviewing ----------------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_approve(move |text| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.decide(|ticket| Verdict::Say {
            ticket,
            text: text.to_string(),
        });
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_discard(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.decide(|ticket| Verdict::Discard { ticket });
        shell.render(&window);
    });

    // --- the rules ----------------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_add_source_rule(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell
            .state
            .editing
            .source_rules
            .get_or_insert_with(Vec::new)
            .push(form::blank_rule());
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_set_source_rule(move |at, row| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        set_rule(shell.state.editing.source_rules.as_mut(), at, &row);
        // Written back into the model as well as into the settings. Each field
        // of a row builds its new value from the other three, and it reads
        // those from the model -- so a row that is not updated here means
        // typing in the second box wipes out what was typed in the first.
        window.get_source_rules().set_row_data(row_at(at), row);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_remove_source_rule(move |at| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        remove_rule(shell.state.editing.source_rules.as_mut(), at);
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_add_target_rule(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell
            .state
            .editing
            .target_rules
            .get_or_insert_with(Vec::new)
            .push(form::blank_rule());
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_set_target_rule(move |at, row| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        set_rule(shell.state.editing.target_rules.as_mut(), at, &row);
        window.get_target_rules().set_row_data(row_at(at), row);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_remove_target_rule(move |at| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        remove_rule(shell.state.editing.target_rules.as_mut(), at);
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    // --- everything else ----------------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_refresh_devices(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        let (found, device_advice) =
            look(&shell.places, shell.runtime, &shell.state.editing);
        shell.state.found = found;
        shell.state.advice.devices_listed(device_advice);
        shell.state.cables = cables_among(&shell.state.found);
        shell.look_again();
        form::show(&window, &shell.state.editing, &shell.state.found);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_set_up(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.set_up();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_check_updates(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.check_updates();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_check_published(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.check_published();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_fetch_model(move |kind, key| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.fetch_model(kind, &key);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_remove_model(move |kind, key| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.remove_model(kind, &key, &window);
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_check_cable(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.check_cable();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_open_data_folder(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        if let Err(why) = open(shell.places.root().as_os_str()) {
            shell
                .state
                .failed(format!("The data folder could not be opened: {why}"));
            shell.render(&window);
        }
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_write_report(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        shell.report(None);
        shell.render(&window);
    });

    // --- the problem on screen -----------------------------------------
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_dismiss_problem(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        let _dismissed = shell.state.dismiss_problem();
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_report_problem(move || {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        // Dismissed as part of reporting: the person is on their way to the
        // browser with the sentence in the report, and a modal still up
        // behind it would be asking them to read it twice.
        if let Some(problem) = shell.state.dismiss_problem() {
            shell.report(Some(&problem.text));
        }
        shell.render(&window);
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    window.on_fix_problem(move |where_to| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        let mut shell = held.borrow_mut();
        let _dismissed = shell.state.dismiss_problem();
        window.set_page(choices::tab_index(&where_to));
        shell.render(&window);
    });

    let watching = window.as_weak();
    window.on_fix(move |where_to| {
        let Some(window) = watching.upgrade() else {
            return;
        };
        // The advice names a tab; the window is the only thing that knows what
        // a tab's number is. See `choices::tab_for`.
        window.set_page(choices::tab_index(&where_to));
    });

    // --- the tray -----------------------------------------------------
    let watching = window.as_weak();
    tray.on_show_window(move || {
        if let Some(window) = watching.upgrade() {
            let _shown = window.show();
        }
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    tray.on_start(move || {
        let mut shell = held.borrow_mut();
        shell.start();
        if let Some(window) = watching.upgrade() {
            shell.render(&window);
        }
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    tray.on_stop(move || {
        let mut shell = held.borrow_mut();
        shell.stop();
        if let Some(window) = watching.upgrade() {
            shell.render(&window);
        }
    });

    let held = Rc::clone(shell);
    let watching = window.as_weak();
    tray.on_speak_clipboard(move || {
        let mut shell = held.borrow_mut();
        shell.say_clipboard();
        // Rendered like every other callback: without this, the "clipboard
        // is empty" sentence sat in the state until something else repainted.
        if let Some(window) = watching.upgrade() {
            shell.render(&window);
        }
    });

    tray.on_quit(|| {
        // The graph is stopped in `run`, after the loop returns, so that a quit
        // from the tray and a quit from anywhere else shut down the same way.
        let _quitting = slint::quit_event_loop();
    });
}

/// A row index as the model wants it.
///
/// Out of range is turned into a row that cannot exist, so `set_row_data`
/// ignores it. An index the window sent for a row that has since gone is a
/// window and a list that have come apart — a bug, but never one worth writing
/// a rule into the wrong slot for.
fn row_at(at: i32) -> usize {
    usize::try_from(at).unwrap_or(usize::MAX)
}

/// Replace one rule in a list, or ignore an index that is not there.
///
/// An index the window sent for a row that has since gone is a window and a
/// list that have come apart — a bug, but not one worth taking the app down
/// for, and never one worth writing a rule into the wrong slot for.
fn set_rule(rules: Option<&mut Vec<Rule>>, at: i32, row: &crate::RuleRow) {
    let Some(rules) = rules else {
        return;
    };
    let Ok(at) = usize::try_from(at) else {
        return;
    };
    if let Some(slot) = rules.get_mut(at) {
        *slot = form::rule_from(row);
    }
}

/// Take one rule out of a list.
fn remove_rule(rules: Option<&mut Vec<Rule>>, at: i32) {
    let Some(rules) = rules else {
        return;
    };
    let Ok(at) = usize::try_from(at) else {
        return;
    };
    if at < rules.len() {
        let _removed = rules.remove(at);
    }
}

/// Open a directory or a URL in whatever the desktop uses for the job.
///
/// One function serves the data folder and the issue form, because the
/// desktop's own "open" verb takes either.
///
/// # Why not `explorer <url>`
///
/// That was the first version, and it opened the Documents folder. Explorer
/// does hand a bare `https://…` to the browser, but a URL with a query
/// string — which an issue form pre-filled with a report is — it reads as a
/// path it cannot find, and falls back to the default folder. And `cmd /C
/// start` would run the URL through cmd's parser, where `&` ends a command
/// and `%` begins a variable; a percent-encoded report is made of both.
/// `ShellExecuteW` is what both of those call in the end, without the
/// parsing in between.
///
/// # Errors
///
/// The opener could not be started. Reported by the caller rather than
/// logged here, because a button that does nothing is exactly the thing the
/// caller has a sentence for.
fn open(target: &std::ffi::OsStr) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

        let wide: Vec<u16> = target.encode_wide().chain(std::iter::once(0)).collect();
        let verb: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
        #[expect(
            unsafe_code,
            reason = "the one Win32 call that opens a URL or a folder without a \
                      command-line parser in between; both strings are \
                      NUL-terminated and outlive the call"
        )]
        // SAFETY: `wide` and `verb` are NUL-terminated UTF-16 buffers that live
        // until after the call returns; the other arguments are null, which
        // the API documents as "use the default".
        let returned = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                wide.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        // The documented contract: a value above 32 is success, and anything
        // else is one of a handful of error codes.
        let code = returned as isize;
        if code > 32 {
            Ok(())
        } else {
            Err(std::io::Error::other(format!(
                "ShellExecuteW returned {code}"
            )))
        }
    }
    #[cfg(not(windows))]
    {
        std::process::Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map(|_child| ())
    }
}

/// The timer that keeps the window in step with the engine.
///
/// A timer rather than a thread posting into the loop: everything it touches
/// belongs to the interface, and the one thing it reads from the engine —
/// [`Running::news`] — never blocks.
#[must_use]
fn ticking(shell: &Rc<RefCell<Shell>>, window: &MainWindow, tray: &Tray) -> slint::Timer {
    let timer = slint::Timer::default();
    let held = Rc::clone(shell);
    let watching = window.as_weak();
    let icon = tray.as_weak();
    timer.start(slint::TimerMode::Repeated, TICK, move || {
        let (Some(window), Some(tray)) = (watching.upgrade(), icon.upgrade()) else {
            return;
        };
        let mut shell = held.borrow_mut();
        let pressed = shell.keys_since();
        let answered = shell.check_finished();
        let fetched = shell.setup_moved(&window);
        let told = shell.update_answered();
        let downloaded = shell.fetch_moved(&window);
        let listed = shell.published_answered();
        let moved = shell.catch_up()
            || pressed
            || answered
            || fetched
            || told
            || downloaded
            || listed;
        shell.render_live(&window, &tray);
        if moved {
            shell.render(&window);
        }
    });
    timer
}
