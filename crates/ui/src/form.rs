//! The settings file, as a form, and back again.
//!
//! # The form is the raw settings, not the checked ones
//!
//! [`voice2tts_core::settings::RawSettings`] is exactly what is in the file:
//! every field optional, nothing checked. That is precisely what a form is —
//! half-filled, sometimes contradictory, on its way to being read.
//!
//! So the window edits a `RawSettings`, and pressing Save runs
//! [`voice2tts_core::settings::RawSettings::parse`] over it. Whatever was
//! repaired comes back as advice and is shown *in the window*, next to the
//! field that caused it.
//!
//! 0.7 did the opposite: the window edited the checked object directly, and
//! `validate()` corrected it on the way past and wrote the correction to the
//! log. The log is not the app. Somebody choosing streaming under
//! push-to-talk saw it stay selected, and nothing happened, and nothing said
//! why.
//!
//! # Saving writes every field, and that is a choice
//!
//! A form has no notion of "untouched" — every control shows a value, and the
//! value it shows is the one the app is going to use. So [`read`] writes them
//! all, and the file that comes out states in full what the app will do.
//!
//! The cost is that a default is frozen at the version that saved it: somebody
//! who never had an opinion about `beam` now has one on record, and a later
//! release improving that default will not reach them. That is accepted
//! because the alternative is worse — a file that is silent about half of what
//! the app is doing is a file nobody can read to find out, and reading it is
//! the first thing anybody does with a bug report.
//!
//! A file **written by hand** still says only what it wants to. `parse` fills
//! in the rest, and nothing here rewrites a file that was not saved.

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

use voice2tts_core::settings::RawSettings;
use voice2tts_core::substitutions::{Match, Rule};

use crate::MainWindow;
use crate::choices::{
    self, ANY_DEVICE, COMPUTES, DEVICES, LANGUAGES, MATCHES, RECOGNITIONS, TRIGGERS,
};

/// One thing a picker can offer.
///
/// # Why "missing" is an entry rather than an absence
///
/// Because the alternative is worse in a way 0.7 shipped. If the microphone in
/// the settings has been unplugged, dropping it from the list means the window
/// shows some *other* microphone as selected — and the moment anybody saves,
/// their choice is gone, replaced by whichever device happened to sort first.
/// 0.7 did exactly that, by substring, and told nobody.
///
/// So it stays in the list, marked, and selected. Nothing is lost by plugging
/// the device back in, and nothing is silently changed by leaving it out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Offered {
    /// It is here, and this is its name.
    Here(String),
    /// It is named in the settings and is not here.
    Missing(String),
}

impl Offered {
    /// The name as the settings file spells it.
    pub(crate) fn name(&self) -> &str {
        match *self {
            Self::Here(ref name) | Self::Missing(ref name) => name,
        }
    }

    /// The name as a person reads it.
    fn label(&self) -> String {
        match *self {
            Self::Here(ref name) => name.clone(),
            Self::Missing(ref name) => format!("{name} — not found"),
        }
    }
}

/// What is installed, and whatever the settings name that is not.
///
/// Held together because they are read together: the window shows all four and
/// a refresh finds all four.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Found {
    /// Microphones, exactly as the system reports them.
    pub(crate) microphones: Vec<Offered>,
    /// Output devices.
    pub(crate) speakers: Vec<Offered>,
    /// Voice keys that actually loaded.
    pub(crate) voices: Vec<Offered>,
    /// Recognition model directory names.
    pub(crate) models: Vec<Offered>,
}

impl Found {
    /// A new list of everything installed.
    pub(crate) const fn new(
        microphones: Vec<Offered>,
        speakers: Vec<Offered>,
        voices: Vec<Offered>,
        models: Vec<Offered>,
    ) -> Self {
        Self {
            microphones,
            speakers,
            voices,
            models,
        }
    }
}

/// Add whatever the settings name and this machine does not have.
///
/// Called once per list when the machine is looked at. See [`Offered`] for why
/// a missing thing is an entry rather than an absence.
pub fn including(present: Vec<String>, chosen: Option<&str>) -> Vec<Offered> {
    let mut offered: Vec<Offered> = present.into_iter().map(Offered::Here).collect();
    if let Some(wanted) = chosen
        && !offered.iter().any(|one| one.name() == wanted)
    {
        offered.push(Offered::Missing(wanted.to_owned()));
    }
    offered
}

/// Where a name sits in a device list, given that index 0 is "no preference".
fn device_index(offered: &[Offered], chosen: Option<&str>) -> i32 {
    let Some(wanted) = chosen else {
        return 0;
    };
    let found = offered.iter().position(|one| one.name() == wanted);
    found.map_or(0, |at| i32::try_from(at.saturating_add(1)).unwrap_or(0))
}

/// The name at an index, or `None` for "system default".
fn device_at(offered: &[Offered], index: i32) -> Option<String> {
    let at = usize::try_from(index).ok()?.checked_sub(1)?;
    offered.get(at).map(|one| one.name().to_owned())
}

/// Where a key sits in a list that has no "default" entry.
fn key_index(offered: &[Offered], chosen: Option<&str>) -> i32 {
    let Some(wanted) = chosen else {
        return 0;
    };
    let found = offered.iter().position(|one| one.name() == wanted);
    i32::try_from(found.unwrap_or(0)).unwrap_or(0)
}

/// The key at an index.
fn key_at(offered: &[Offered], index: i32) -> Option<String> {
    let at = usize::try_from(index).ok()?;
    offered.get(at).map(|one| one.name().to_owned())
}

/// The words for a list, in the same order as its values.
fn worded(offered: &[Offered]) -> Vec<slint::SharedString> {
    offered
        .iter()
        .map(|one| slint::SharedString::from(one.label()))
        .collect()
}

/// Fill the window from the settings file.
///
/// Everything the window shows comes from here, in one pass, so there is no
/// state that is "usually" in step.
pub fn show(window: &MainWindow, raw: &RawSettings, found: &Found) {
    window.set_triggers(models_of(TRIGGERS.labels(|one| one.as_str().to_owned())));
    window.set_recognitions(models_of(
        RECOGNITIONS.labels(|one| one.as_str().to_owned()),
    ));
    window.set_compute_devices(models_of(DEVICES.labels(|one| one.as_str().to_owned())));
    window.set_computes(models_of(COMPUTES.labels(|one| one.as_str().to_owned())));
    window.set_languages(models_of(LANGUAGES.labels(|one| one.name().to_owned())));
    window.set_match_kinds(models_of(
        MATCHES.labels(|one| choices::match_word(one).to_owned()),
    ));
    window.set_translations(models_of(
        choices::METHODS
            .iter()
            .map(|one| slint::SharedString::from(*one))
            .collect(),
    ));

    let with_default = |offered: &[Offered]| {
        let mut all = Vec::with_capacity(offered.len().saturating_add(1));
        all.push(slint::SharedString::from(ANY_DEVICE));
        all.extend(worded(offered));
        models_of(all)
    };
    window.set_microphones(with_default(&found.microphones));
    window.set_speakers(with_default(&found.speakers));
    window.set_voices(models_of(worded(&found.voices)));
    window.set_whisper_models(models_of(worded(&found.models)));

    // The closed sets read their own default when the file says nothing, which
    // is the same default `parse` would apply -- so the window shows what the
    // app would actually do rather than a blank.
    window.set_trigger(
        TRIGGERS.index_of(
            raw.trigger
                .as_deref()
                .and_then(|word| voice2tts_core::modes::TriggerMode::parse(word).ok())
                .unwrap_or_default(),
        ),
    );
    window.set_recognition(
        RECOGNITIONS.index_of(
            raw.recognition
                .as_deref()
                .and_then(|word| voice2tts_core::modes::RecognitionMode::parse(word).ok())
                .unwrap_or_default(),
        ),
    );
    window.set_compute_device(
        DEVICES.index_of(
            raw.device
                .as_deref()
                .and_then(|word| voice2tts_core::modes::SttDevice::parse(word).ok())
                .unwrap_or_default(),
        ),
    );
    window.set_compute(
        COMPUTES.index_of(
            raw.compute
                .as_deref()
                .and_then(|word| voice2tts_core::modes::ComputeType::parse(word).ok())
                .unwrap_or_default(),
        ),
    );
    window.set_speaking(
        LANGUAGES.index_of(
            raw.speaking
                .as_deref()
                .and_then(|code| voice2tts_core::language::Language::parse(code).ok())
                .unwrap_or(voice2tts_core::language::Language::English),
        ),
    );
    window.set_target(
        LANGUAGES.index_of(
            raw.target
                .as_deref()
                .and_then(|code| voice2tts_core::language::Language::parse(code).ok())
                .unwrap_or(voice2tts_core::language::Language::English),
        ),
    );
    window.set_translation(choices::method_index(
        raw.translate.as_deref().unwrap_or("off"),
    ));

    window.set_voice(key_index(&found.voices, raw.voice.as_deref()));
    window.set_whisper_model(key_index(&found.models, raw.model.as_deref()));
    window.set_microphone(device_index(&found.microphones, raw.microphone.as_deref()));
    window.set_speaker(device_index(&found.speakers, raw.speaker.as_deref()));

    window.set_beam(i32::from(raw.beam.unwrap_or(1)));
    window.set_threads(i32::from(raw.threads.unwrap_or(0)));
    window.set_review_seconds(i32::from(raw.review_seconds.unwrap_or(0)));
    window.set_monitor_gain(raw.monitor_gain.unwrap_or(1.0));

    // Shown as the settings file spells them, and shown as the *defaults*
    // when the file says nothing -- so the field says which key actually
    // works rather than sitting empty next to a key that does.
    let (settled, _advice) = raw.clone().parse();
    window.set_talk_key(settled.talk_key().to_string().as_str().into());
    window.set_clipboard_key(settled.clipboard_key().to_string().as_str().into());
    window.set_stop_key(settled.stop_key().to_string().as_str().into());

    window.set_source_rules(rules_shown(raw.source_rules.as_deref().unwrap_or(&[])));
    window.set_target_rules(rules_shown(raw.target_rules.as_deref().unwrap_or(&[])));
}

/// Read the form back into a settings file.
///
/// The rules are **not** read from the window: they are edited in place
/// through their own callbacks, so the caller already holds them. Everything
/// else is a picker or a number, and comes from here.
pub fn read(window: &MainWindow, found: &Found, into: &mut RawSettings) {
    into.trigger = Some(TRIGGERS.at(window.get_trigger()).as_str().to_owned());
    into.recognition = Some(
        RECOGNITIONS
            .at(window.get_recognition())
            .as_str()
            .to_owned(),
    );
    into.device = Some(DEVICES.at(window.get_compute_device()).as_str().to_owned());
    into.compute = Some(COMPUTES.at(window.get_compute()).as_str().to_owned());
    into.speaking = Some(LANGUAGES.at(window.get_speaking()).code().to_owned());
    into.translate = Some(choices::method_at(window.get_translation()).to_owned());
    // Written only when it is used. `target` means nothing unless a chain is
    // doing the translating -- the recogniser can only ever produce English --
    // and a file that states an unused target earns itself a line of advice
    // saying so, every time it is saved. See `Translation` in `core`.
    into.target = if choices::method_needs_target(window.get_translation()) {
        Some(LANGUAGES.at(window.get_target()).code().to_owned())
    } else {
        None
    };

    into.voice = key_at(&found.voices, window.get_voice());
    into.model = key_at(&found.models, window.get_whisper_model());
    into.microphone = device_at(&found.microphones, window.get_microphone());
    into.speaker = device_at(&found.speakers, window.get_speaker());

    // Whatever was typed, exactly. `parse` is what decides whether it is a
    // key combination, and it says so out loud -- so a typo shows up as a
    // line in the window rather than as a key that quietly never fires.
    into.talk_key = Some(window.get_talk_key().to_string());
    into.clipboard_key = Some(window.get_clipboard_key().to_string());
    into.stop_key = Some(window.get_stop_key().to_string());

    into.beam = Some(u8::try_from(window.get_beam()).unwrap_or(1));
    into.threads = Some(u16::try_from(window.get_threads()).unwrap_or(0));
    into.review_seconds = Some(u16::try_from(window.get_review_seconds()).unwrap_or(0));
    into.monitor_gain = Some(window.get_monitor_gain());
}

/// One rule, on its way to the window.
fn rules_shown(rules: &[Rule]) -> slint::ModelRc<crate::RuleRow> {
    let rows: Vec<crate::RuleRow> = rules
        .iter()
        .map(|rule| crate::RuleRow {
            pattern: rule.pattern().into(),
            becomes: rule.replacement().into(),
            match_kind: MATCHES.index_of(rule.matching()),
            ignore_case: choices::case_is_ignored(rule.case()),
        })
        .collect();
    models_of(rows)
}

/// One row, on its way back into a rule.
///
/// A row whose pattern is empty is still a rule: somebody is in the middle of
/// typing it. `Substituter::compile` is what refuses an unusable one, out
/// loud, and it is the only thing that gets to.
pub fn rule_from(row: &crate::RuleRow) -> Rule {
    Rule::builder()
        .pattern(row.pattern.to_string())
        .replacement(row.becomes.to_string())
        .matching(MATCHES.at(row.match_kind))
        .case(choices::case_from(row.ignore_case))
        .build()
}

/// A rule the Add button makes: empty, literal, any case.
pub fn blank_rule() -> Rule {
    Rule::builder()
        .pattern(String::new())
        .replacement(String::new())
        .matching(Match::Words)
        .build()
}

/// Wrap a vector in the model type Slint wants.
fn models_of<T: Clone + 'static>(items: Vec<T>) -> slint::ModelRc<T> {
    slint::ModelRc::new(slint::VecModel::from(items))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<Offered> {
        vec![
            Offered::Here("Microphone (USB)".to_owned()),
            Offered::Here("Line In".to_owned()),
        ]
    }

    /// Index 0 is "system default", not the first device. Getting this off by
    /// one means the app quietly listens to the wrong microphone, which is
    /// exactly the class of bug 0.7 shipped by matching device names on
    /// substrings.
    #[test]
    fn the_first_entry_of_a_device_list_is_no_preference() {
        assert_eq!(device_index(&names(), None), 0);
        assert_eq!(device_at(&names(), 0), None);
        assert_eq!(device_index(&names(), Some("Line In")), 2);
        assert_eq!(device_at(&names(), 2).as_deref(), Some("Line In"));
    }

    /// The 0.7 bug, as a test. A microphone that has been unplugged since the
    /// settings were written stays in the list, marked, and stays selected — so
    /// saving does not quietly replace a choice with whichever device happened
    /// to sort first.
    #[test]
    fn a_device_that_is_gone_is_still_offered_and_still_chosen() {
        let gone = "Headset that was sold";
        let offered = including(vec!["Microphone (USB)".to_owned()], Some(gone));
        let index = device_index(&offered, Some(gone));
        assert_ne!(index, 0, "it must not fall back to the system default");
        assert_eq!(device_at(&offered, index).as_deref(), Some(gone));
        assert!(
            offered
                .iter()
                .any(|one| matches!(*one, Offered::Missing(_))),
            "and it has to be marked as missing"
        );
    }

    /// A machine that has the device does not gain a second entry for it.
    #[test]
    fn a_device_that_is_here_is_offered_once() {
        let offered = including(vec!["Line In".to_owned()], Some("Line In"));
        assert_eq!(offered.len(), 1);
        assert_eq!(offered.first(), Some(&Offered::Here("Line In".to_owned())));
    }

    /// A missing entry reads differently from a present one, or nobody would
    /// know why their microphone is not working.
    #[test]
    fn a_missing_entry_says_so() {
        let here = Offered::Here("Line In".to_owned());
        let gone = Offered::Missing("Line In".to_owned());
        assert_eq!(here.name(), gone.name());
        assert_ne!(here.label(), gone.label());
        assert!(gone.label().contains("not found"), "{}", gone.label());
    }

    /// Every device name survives being shown and read back.
    #[test]
    fn a_device_name_survives_the_round_trip() {
        for (at, one) in names().iter().enumerate() {
            let index = device_index(&names(), Some(one.name()));
            assert_eq!(device_at(&names(), index).as_deref(), Some(one.name()));
            assert_eq!(usize::try_from(index).unwrap_or(0), at.saturating_add(1));
        }
    }

    #[test]
    fn a_blank_rule_is_a_literal_whole_word_rule() {
        let rule = blank_rule();
        assert_eq!(rule.matching(), Match::Words);
        assert!(rule.enabled(), "a rule somebody just added is on");
    }
}
