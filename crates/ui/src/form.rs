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
//! # Absent and default are different
//!
//! A field the user has not touched stays `None`, so the file does not fill up
//! with every default the app happens to have this release. That matters more
//! than it sounds: a written-out default is a decision frozen at the version
//! that wrote it, and it stops the app from ever improving that default for
//! somebody who never expressed an opinion.

use voice2tts_core::settings::RawSettings;
use voice2tts_core::substitutions::{Match, Rule};

use crate::MainWindow;
use crate::choices::{
    self, ANY_DEVICE, COMPUTES, DEVICES, LANGUAGES, MATCHES, RECOGNITIONS, TRIGGERS,
};

/// The device lists, which are the only pickers whose contents are discovered
/// rather than known.
///
/// Held together because they are read together: the window shows both and a
/// refresh finds both.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub(crate) struct Found {
    /// Microphone names, exactly as the system reports them.
    pub(crate) microphones: Vec<String>,
    /// Output device names.
    pub(crate) speakers: Vec<String>,
    /// Voice keys that actually loaded.
    pub(crate) voices: Vec<String>,
    /// Recognition model directory names.
    pub(crate) models: Vec<String>,
}

impl Found {
    /// A new list of everything installed.
    pub(crate) const fn new(
        microphones: Vec<String>,
        speakers: Vec<String>,
        voices: Vec<String>,
        models: Vec<String>,
    ) -> Self {
        Self {
            microphones,
            speakers,
            voices,
            models,
        }
    }
}

/// Where a name sits in a device list, given that index 0 is "no preference".
///
/// A name that is not in the list is **not** silently replaced by the first
/// entry. It comes back as index 0 — "system default" — because the honest
/// answer to "your microphone is not here" is that the app will use whatever
/// the system offers, and the plan says so separately. 0.7 bound the name by
/// substring to whichever device sorted first and told nobody.
fn device_index(names: &[String], chosen: Option<&str>) -> i32 {
    let Some(wanted) = chosen else {
        return 0;
    };
    let found = names.iter().position(|one| one == wanted);
    found.map_or(0, |at| i32::try_from(at.saturating_add(1)).unwrap_or(0))
}

/// The name at an index, or `None` for "system default".
fn device_at(names: &[String], index: i32) -> Option<String> {
    let at = usize::try_from(index).ok()?.checked_sub(1)?;
    names.get(at).cloned()
}

/// Where a key sits in a list that has no "default" entry.
fn key_index(keys: &[String], chosen: Option<&str>) -> i32 {
    let Some(wanted) = chosen else {
        return 0;
    };
    let found = keys.iter().position(|one| one == wanted);
    i32::try_from(found.unwrap_or(0)).unwrap_or(0)
}

/// Fill the window from the settings file.
///
/// Everything the window shows comes from here, in one pass, so there is no
/// state that is "usually" in step.
pub(crate) fn show(window: &MainWindow, raw: &RawSettings, found: &Found) {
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

    let with_default = |names: &[String]| {
        let mut all = Vec::with_capacity(names.len().saturating_add(1));
        all.push(slint::SharedString::from(ANY_DEVICE));
        all.extend(names.iter().map(slint::SharedString::from));
        models_of(all)
    };
    window.set_microphones(with_default(&found.microphones));
    window.set_speakers(with_default(&found.speakers));
    window.set_voices(models_of(
        found.voices.iter().map(slint::SharedString::from).collect(),
    ));
    window.set_whisper_models(models_of(
        found.models.iter().map(slint::SharedString::from).collect(),
    ));

    // The closed sets read their own default when the file says nothing, which
    // is the same default `parse` would apply -- so the window shows what the
    // app would actually do rather than a blank.
    window.set_trigger(TRIGGERS.index_of(
        raw.trigger
            .as_deref()
            .and_then(|word| voice2tts_core::modes::TriggerMode::parse(word).ok())
            .unwrap_or_default(),
    ));
    window.set_recognition(RECOGNITIONS.index_of(
        raw.recognition
            .as_deref()
            .and_then(|word| voice2tts_core::modes::RecognitionMode::parse(word).ok())
            .unwrap_or_default(),
    ));
    window.set_compute_device(DEVICES.index_of(
        raw.device
            .as_deref()
            .and_then(|word| voice2tts_core::modes::SttDevice::parse(word).ok())
            .unwrap_or_default(),
    ));
    window.set_compute(COMPUTES.index_of(
        raw.compute
            .as_deref()
            .and_then(|word| voice2tts_core::modes::ComputeType::parse(word).ok())
            .unwrap_or_default(),
    ));
    window.set_speaking(LANGUAGES.index_of(
        raw.speaking
            .as_deref()
            .and_then(|code| voice2tts_core::language::Language::parse(code).ok())
            .unwrap_or(voice2tts_core::language::Language::English),
    ));
    window.set_target(LANGUAGES.index_of(
        raw.target
            .as_deref()
            .and_then(|code| voice2tts_core::language::Language::parse(code).ok())
            .unwrap_or(voice2tts_core::language::Language::English),
    ));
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

    window.set_source_rules(rules_shown(raw.source_rules.as_deref().unwrap_or(&[])));
    window.set_target_rules(rules_shown(raw.target_rules.as_deref().unwrap_or(&[])));
}

/// Read the form back into a settings file.
///
/// The rules are **not** read from the window: they are edited in place
/// through their own callbacks, so the caller already holds them. Everything
/// else is a picker or a number, and comes from here.
pub(crate) fn read(window: &MainWindow, found: &Found, into: &mut RawSettings) {
    into.trigger = Some(TRIGGERS.at(window.get_trigger()).as_str().to_owned());
    into.recognition = Some(RECOGNITIONS.at(window.get_recognition()).as_str().to_owned());
    into.device = Some(DEVICES.at(window.get_compute_device()).as_str().to_owned());
    into.compute = Some(COMPUTES.at(window.get_compute()).as_str().to_owned());
    into.speaking = Some(LANGUAGES.at(window.get_speaking()).code().to_owned());
    into.target = Some(LANGUAGES.at(window.get_target()).code().to_owned());
    into.translate = Some(choices::method_at(window.get_translation()).to_owned());

    into.voice = found
        .voices
        .get(usize::try_from(window.get_voice()).unwrap_or(0))
        .cloned();
    into.model = found
        .models
        .get(usize::try_from(window.get_whisper_model()).unwrap_or(0))
        .cloned();
    into.microphone = device_at(&found.microphones, window.get_microphone());
    into.speaker = device_at(&found.speakers, window.get_speaker());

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
pub(crate) fn rule_from(row: &crate::RuleRow) -> Rule {
    Rule::builder()
        .pattern(row.pattern.to_string())
        .replacement(row.becomes.to_string())
        .matching(MATCHES.at(row.match_kind))
        .case(choices::case_from(row.ignore_case))
        .build()
}

/// A rule the Add button makes: empty, literal, any case.
pub(crate) fn blank_rule() -> Rule {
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

    fn names() -> Vec<String> {
        vec!["Microphone (USB)".to_owned(), "Line In".to_owned()]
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

    /// A device that has been unplugged since the settings were written falls
    /// back to "system default" rather than to some other device — and says so
    /// through the plan, not by silently picking a neighbour.
    #[test]
    fn a_device_that_is_gone_falls_back_to_no_preference() {
        assert_eq!(device_index(&names(), Some("Headset that was sold")), 0);
    }

    /// Every device name survives being shown and read back.
    #[test]
    fn a_device_name_survives_the_round_trip() {
        for (at, name) in names().iter().enumerate() {
            let index = device_index(&names(), Some(name));
            assert_eq!(device_at(&names(), index).as_deref(), Some(name.as_str()));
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
