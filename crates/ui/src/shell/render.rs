//! The two functions that paint, and the contract that there are two.
//!
//! # Who writes to the window
//!
//! Exactly four writers, and each has a reason to exist:
//!
//! - [`super::Shell::render`] — the full paint, run when state changed. It
//!   reads [`super::state::ShellState`] and writes every property the state
//!   owns, so the window can never hold a mixture of two states.
//! - [`super::Shell::render_live`] — the per-tick paint: the review
//!   countdown and the tray mirrors, which change with the clock rather
//!   than with events.
//! - `form::show` — the settings form, painted when the *file* side of the
//!   form changes (open, revert, rule edits, refresh, and the end of a first
//!   run, which is when the pickers first have anything to list).
//! - one-time init in [`super::run`] — properties asked of the system once,
//!   like the autostart tick.
//!
//! Two writes happen in callbacks and are sanctioned because they echo the
//! user's own gesture, not app state: `fix` and `fix-problem` turning to the
//! tab the person clicked for, and the rule callbacks writing the row just
//! edited back into its model (each field of a row derives from the other
//! three).
//! Nothing else touches a property — that is how 0.7's window came to say
//! "speaking" about a device that had been unplugged for a minute.

use slint::ComponentHandle as _;
use voice2tts_core::advice::Advice;
use voice2tts_core::plan::Plan;

use voice2tts_engine::downloads::{Kind, Row};

use super::state::Remedy;
use crate::Activity;
use crate::choices;
use crate::form;
use crate::{Fact, Line, MainWindow, ModelKind, ModelRow, Tray};
use voice2tts_engine::events::Doing;

impl super::Shell {
    /// Write everything the window shows, in one pass.
    pub(super) fn render(&mut self, window: &MainWindow) {
        // First: serious advice that appeared since the last paint becomes
        // a problem, and a review or a problem that needs eyes brings the
        // window up. Failing to is itself a problem.
        self.state.raise_new_advice();
        if self.state.take_wants_front()
            && let Err(why) = window.show()
        {
            tracing::error!(%why, "the window could not be shown");
            self.state.failed(format!(
                "Something needs your attention and the window could not be shown: {why}"
            ));
        }

        let doing = if self.running.is_some() {
            self.state.doing_now()
        } else {
            Doing::Idle
        };
        window.set_doing(doing.to_string().into());
        window.set_activity(activity_of(doing));
        window.set_running(self.running.is_some());
        window.set_notice(self.state.notice.as_str().into());

        let (problem, fix_on) = problem_shown(&self.state);
        window.set_problem(problem.into());
        window.set_problem_fix_on(fix_on.into());

        window.set_reviewing(self.state.review.is_some());
        window.set_review_text(
            self.state
                .review
                .as_ref()
                .map(|review| review.text.as_str())
                .unwrap_or_default()
                .into(),
        );

        let facts: Vec<Fact> = self
            .state
            .plan
            .as_ref()
            .map(Plan::facts)
            .unwrap_or_default()
            .into_iter()
            .map(|(name, value)| Fact {
                name: name.into(),
                value: value.as_str().into(),
            })
            .collect();
        window.set_plan_facts(slint::ModelRc::new(slint::VecModel::from(facts)));

        window.set_missing(
            self.state
                .missing
                .clone()
                .unwrap_or_default()
                .as_str()
                .into(),
        );
        window.set_progress(self.state.progress.as_str().into());
        window.set_setting_up(self.setting_up.is_running());

        let plan_advice: &[Advice] = self.state.plan.as_ref().map_or(&[], Plan::advice);
        let advice: Vec<Line> = self
            .state
            .advice
            .all()
            .chain(plan_advice)
            .map(|one| Line {
                text: one.text().into(),
                serious: one.is_serious(),
                fix_on: choices::tab_for(one.at()).unwrap_or_default().into(),
            })
            .collect();
        window.set_advice(slint::ModelRc::new(slint::VecModel::from(advice)));

        window.set_history(slint::ModelRc::new(slint::VecModel::from(
            self.state.history.clone(),
        )));

        let cable = self
            .state
            .cables
            .first()
            .map(voice2tts_core::cable::Cable::describe)
            .unwrap_or_default();
        window.set_release(self.state.release.as_str().into());
        window.set_checking_updates(self.asking.is_running());
        // Says nothing at all on a processor-only build: somebody running one
        // was never promised a GPU, and a permanent notice about a feature
        // that is not in their copy is noise.
        window.set_graphics(
            voice2tts_models::cuda::usable()
                .describe()
                .unwrap_or_default()
                .as_str()
                .into(),
        );

        window.set_cable(cable.as_str().into());
        window.set_cable_proof(self.state.proof.as_str().into());
        window.set_checking(self.checking.is_running());

        // The Models page: two lists, all the engine's words. Nothing here
        // decides what is installed or what is available.
        window.set_installed_models(rows_of(&self.state.installed));
        window.set_available_models(rows_of(&self.state.available));
        window.set_published_status(self.state.published_status.as_str().into());
        window.set_checking_published(self.asking_published.is_running());
        window.set_fetching(self.fetching.is_running());
        window.set_fetch_progress(self.state.fetch_progress.as_str().into());

        window.set_unsaved(self.unsaved(window));
    }

    /// The per-tick paint: what changes with the clock, not with events.
    pub(super) fn render_live(&self, window: &MainWindow, tray: &Tray) {
        window.set_review_countdown(
            self.state
                .countdown(std::time::Instant::now())
                .as_str()
                .into(),
        );
        tray.set_doing(if self.running.is_some() {
            self.state.doing_now().to_string().into()
        } else {
            "idle".into()
        });
        tray.set_running(self.running.is_some());
    }

    /// Whether the form asks for something different from what is running.
    ///
    /// Compared **after parsing**, not as text. A form always writes every
    /// field out — that is what a form is — while a settings file left alone
    /// says nothing about the fields nobody touched. Comparing the two as text
    /// would report a fresh install as unsaved before anybody had touched a
    /// control, which is the sort of small lie that teaches people to ignore
    /// the interface.
    ///
    /// The saved side is `state.settings` — already parsed, kept in step by
    /// `replan` — so this is one parse per render, not two.
    fn unsaved(&self, window: &MainWindow) -> bool {
        let mut asked = self.state.editing.clone();
        form::read(window, &self.state.found, &mut asked);
        asked.parse().0 != self.state.settings
    }
}

/// The problem on screen and what its button does: the tab to turn to, or
/// an empty tab when the remedy is the bug report.
fn problem_shown(state: &super::state::ShellState) -> (String, &'static str) {
    state.problem().map_or_else(
        || (String::new(), ""),
        |shown| {
            let tab = match shown.remedy {
                Remedy::Fix(at) => choices::tab_for(at).unwrap_or_default(),
                Remedy::Report => "",
            };
            (shown.text.clone(), tab)
        },
    )
}

/// One list of the Models page, as the window draws it.
fn rows_of(rows: &[Row]) -> slint::ModelRc<ModelRow> {
    let drawn: Vec<ModelRow> = rows
        .iter()
        .map(|row| ModelRow {
            kind: match row.kind() {
                Kind::Recogniser => ModelKind::Recogniser,
                Kind::Voice => ModelKind::Voice,
                Kind::Translation => ModelKind::Pair,
            },
            key: row.key().into(),
            label: row.label().into(),
            detail: row.detail().into(),
            size: if row.megabytes() == 0 {
                String::new().into()
            } else {
                format!("{} MB", row.megabytes()).into()
            },
            installed: row.is_installed(),
        })
        .collect();
    slint::ModelRc::new(slint::VecModel::from(drawn))
}

/// The status dot's colour key, from what the engine says it is doing.
///
/// Exhaustive on purpose: a new `Doing` has to say what the dot shows.
const fn activity_of(doing: Doing) -> Activity {
    match doing {
        Doing::Idle => Activity::Idle,
        Doing::Listening => Activity::Listening,
        Doing::Hearing => Activity::Hearing,
        Doing::Thinking => Activity::Thinking,
        Doing::Speaking => Activity::Speaking,
    }
}
