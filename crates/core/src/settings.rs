//! What the user asked for, checked once at the edge.
//!
//! # Two types, and only one of them can be constructed
//!
//! [`RawSettings`] is exactly what is in the file: permissive, every field
//! optional, unknown keys tolerated. It is never used to run anything.
//!
//! [`Settings`] is what the rest of the app sees. Every field is already legal,
//! because the only way to obtain one is [`RawSettings::parse`]. There is no
//! `validate()` to forget to call and no moment where a half-checked value is
//! in flight — which in 0.7 was every moment between `from_dict` and
//! `validate`, and the reason `review_timeout_s = 0` could reach a caller that
//! trusted it.
//!
//! # Repairs come back
//!
//! `parse` returns `(Settings, Vec<Advice>)`. It cannot log and forget, because
//! it has nowhere to log to — `core` has no I/O. That is the constraint doing
//! design work: a config that was quietly corrected looked identical to one
//! that was right all along, and 0.7 shipped that for three releases.
//!
//! # Illegal states
//!
//! [`Translation`]'s variants carry their own data, so "translating with models
//! but no target language" and "translating by recogniser with a target that is
//! ignored" are not states anyone can write down. 0.7 needed a whole enum plus
//! three loose fields plus a comment to approximate this.

use serde::{Deserialize, Serialize};

use crate::advice::Advice;
use crate::language::{Heard, Language};
use crate::modes::{RecognitionMode, TriggerMode};
use crate::units::{BeamSize, Gain, ReviewTimeout};

/// How speech gets from one language to another, if at all.
///
/// Three variants, each carrying exactly what that way of working needs and
/// nothing it does not. The recogniser can only ever produce English, so there
/// is no target to ignore; a model chain needs both ends, so it has both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Translation {
    /// Speak what was said.
    Off,
    /// A downloaded chain translates it.
    ///
    /// Whether a chain actually exists for this pair is not a settings
    /// question — it depends on what is installed, which `core` deliberately
    /// cannot see. The plan asks a catalogue and produces [`Advice`] if not.
    Models {
        /// What the speaker is saying.
        source: Language,
        /// What the far end should hear.
        target: Language,
    },
    /// The recogniser translates it itself, to English, for free.
    Recogniser {
        /// What the speaker is saying. There is no target: it is always English.
        source: Language,
    },
}

impl Translation {
    /// The language the recogniser must understand.
    ///
    /// `None` when nothing is being translated, in which case the recognition
    /// language setting decides and this type has no opinion.
    #[must_use]
    pub fn source(self) -> Option<Heard> {
        todo!("the source of the two translating variants; see the tests")
    }

    /// Whether a downloaded chain has to be loaded.
    ///
    /// Not "is translation on" — the recogniser translates without a chain, and
    /// asking the wrong one of those two questions is how a 0.7 config came to
    /// translate twice.
    #[must_use]
    pub fn needs_chain(self) -> bool {
        todo!("Models, and nothing else")
    }
}

/// Everything the app needs to know, already checked.
///
/// `#[non_exhaustive]` with private fields: the only way to make one is to
/// parse it, so no test and no caller can assemble a `Settings` that skipped
/// the checks and then wonder why it behaves differently from a real one.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Settings {
    trigger: TriggerMode,
    recognition: RecognitionMode,
    translation: Translation,
    /// The language spoken, when nothing is being translated.
    speaking: Heard,
    voice: String,
    beam: BeamSize,
    review: Option<ReviewTimeout>,
    monitor_gain: Gain,
}

impl Settings {
    /// How speech is started.
    #[must_use]
    pub fn trigger(&self) -> TriggerMode {
        todo!("return the stored value")
    }

    /// When recognition happens.
    #[must_use]
    pub fn recognition(&self) -> RecognitionMode {
        todo!("return the stored value")
    }

    /// Whether and how speech is translated.
    #[must_use]
    pub fn translation(&self) -> Translation {
        todo!("return the stored value")
    }

    /// The language the recogniser must understand.
    ///
    /// Taken from the translation source when translating, and from the
    /// recognition-language setting when not. One question, one answer — 0.7
    /// had two fields for this and five places that combined them differently.
    #[must_use]
    pub fn heard(&self) -> Heard {
        todo!("translation source if translating, otherwise `speaking`")
    }

    /// The voice key, as it appears in the voices directory.
    #[must_use]
    pub fn voice(&self) -> &str {
        todo!("return the stored value")
    }

    /// How many candidates the recogniser carries.
    #[must_use]
    pub fn beam(&self) -> BeamSize {
        todo!("return the stored value")
    }

    /// How long to wait for approval, or `None` when review is off.
    ///
    /// An `Option` rather than a bool plus a duration: "review is on but there
    /// is no timeout" is the state that held 0.7's pipeline open forever, and
    /// it is not expressible here.
    #[must_use]
    pub fn review(&self) -> Option<ReviewTimeout> {
        todo!("return the stored value")
    }

    /// The local monitor's gain.
    #[must_use]
    pub fn monitor_gain(&self) -> Gain {
        todo!("return the stored value")
    }
}

/// Exactly what is in the file. Never used to run anything.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct RawSettings {
    /// `ptt`, `vad` or `both`.
    pub trigger: Option<String>,
    /// `sentence` or `streaming`.
    pub recognition: Option<String>,
    /// `off`, `models` or `recogniser`.
    pub translate: Option<String>,
    /// Two-letter code.
    pub speaking: Option<String>,
    /// Two-letter code. Only meaningful with `translate = "models"`.
    pub target: Option<String>,
    /// A voice key from the voices directory.
    pub voice: Option<String>,
    /// 1 to 10.
    pub beam: Option<u8>,
    /// Seconds. Absent or `0` means review is off.
    pub review_seconds: Option<u16>,
    /// 0.0 to 4.0.
    pub monitor_gain: Option<f32>,
}

impl RawSettings {
    /// Check everything once, and say what could not be honoured.
    ///
    /// Never fails. A settings file is the user's work and a single bad line
    /// must not stop the app starting — but every substitution made on their
    /// behalf comes back in the second half of the pair, and the caller is
    /// expected to show it.
    #[must_use]
    pub fn parse(self) -> (Settings, Vec<Advice>) {
        todo!("check each field, collect Advice, never fail; see the tests")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advice::Where;

    fn parse(toml: &str) -> (Settings, Vec<Advice>) {
        toml::from_str::<RawSettings>(toml)
            .expect("the fixture is valid TOML")
            .parse()
    }

    #[test]
    fn an_empty_file_is_a_working_configuration() {
        let (settings, advice) = parse("");
        assert!(advice.is_empty(), "defaults are not a repair: {advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Ptt);
        assert_eq!(settings.recognition(), RecognitionMode::Sentence);
        assert_eq!(settings.translation(), Translation::Off);
    }

    #[test]
    fn it_reads_what_was_written() {
        let (settings, advice) = parse(
            r#"
            trigger = "vad"
            recognition = "streaming"
            speaking = "de"
            beam = 4
            "#,
        );
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Vad);
        assert_eq!(settings.recognition(), RecognitionMode::Streaming);
        assert_eq!(settings.heard().language(), Language::German);
    }

    /// The 0.7 bug with nowhere left to live. `Event.wait(0)` means *no*
    /// timeout, so a review window lost behind a game held the pipeline open
    /// forever -- in the one feature whose purpose is that nothing unreviewed
    /// is spoken.
    #[test]
    fn review_is_off_or_bounded_and_never_forever() {
        let (off, _) = parse("review_seconds = 0");
        assert_eq!(off.review(), None, "zero means off, not wait forever");

        let (on, advice) = parse("review_seconds = 30");
        assert!(advice.is_empty(), "{advice:?}");
        assert!(on.review().is_some());
    }

    /// A value the build does not understand is repaired AND reported. Silence
    /// here is what made a corrected config indistinguishable from a correct
    /// one.
    #[test]
    fn an_unknown_value_is_repaired_and_reported() {
        let (settings, advice) = parse(r#"trigger = "telepathy""#);
        assert_eq!(
            settings.trigger(),
            TriggerMode::Ptt,
            "falls back to the default"
        );
        assert_eq!(advice.len(), 1, "exactly one piece of advice: {advice:?}");
        assert!(
            advice[0].text().contains("telepathy"),
            "{}",
            advice[0].text()
        );
        assert_eq!(advice[0].at(), Where::Triggers, "and where to fix it");
    }

    /// Streaming needs the VAD to say when speech starts. Push-to-talk hands
    /// over one finished recording, so there is nothing left to stream. 0.7
    /// accepted the pair and merely logged, which meant choosing streaming
    /// under push-to-talk changed nothing and said nothing.
    #[test]
    fn streaming_under_push_to_talk_is_refused_not_ignored() {
        let (settings, advice) = parse(
            r#"
            trigger = "ptt"
            recognition = "streaming"
            "#,
        );
        assert_eq!(settings.recognition(), RecognitionMode::Sentence);
        assert!(
            advice.iter().any(|a| a.text().contains("push-to-talk")),
            "the refusal has to be reported: {advice:?}"
        );
    }

    /// A number outside its range is pulled back, and said out loud.
    #[test]
    fn a_beam_outside_its_range_is_pulled_back() {
        let (settings, advice) = parse("beam = 99");
        assert_eq!(
            settings.beam(),
            BeamSize::try_new(10).expect("ten is legal")
        );
        assert!(!advice.is_empty(), "a silent clamp is the bug");
    }

    #[test]
    fn translating_by_models_carries_both_ends() {
        let (settings, advice) = parse(
            r#"
            translate = "models"
            speaking = "en"
            target = "ja"
            "#,
        );
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(
            settings.translation(),
            Translation::Models {
                source: Language::English,
                target: Language::Japanese
            }
        );
        assert!(settings.translation().needs_chain());
        assert_eq!(settings.heard().language(), Language::English);
    }

    /// The recogniser only ever produces English, so a target is meaningless.
    /// It is not a field on that variant, so setting one is worth a note rather
    /// than being silently carried around and ignored.
    #[test]
    fn translating_by_recogniser_has_no_target_to_ignore() {
        let (settings, advice) = parse(
            r#"
            translate = "recogniser"
            speaking = "de"
            target = "fr"
            "#,
        );
        assert_eq!(
            settings.translation(),
            Translation::Recogniser {
                source: Language::German
            }
        );
        assert!(!settings.translation().needs_chain(), "no chain is loaded");
        assert!(
            advice.iter().any(|a| a.text().contains("English")),
            "a target that cannot be reached is worth saying: {advice:?}"
        );
    }

    /// The combination 0.7 could write down and this one cannot: Whisper
    /// translating to English AND a chain translating that again.
    #[test]
    fn translating_twice_is_not_expressible() {
        for mode in ["off", "models", "recogniser"] {
            let (settings, _) = parse(&format!(
                r#"
                translate = "{mode}"
                speaking = "de"
                target = "en"
                "#
            ));
            let translation = settings.translation();
            let by_recogniser = matches!(translation, Translation::Recogniser { .. });
            assert!(
                !(by_recogniser && translation.needs_chain()),
                "{mode}: both ways at once"
            );
        }
    }

    /// An unknown key is the user's typo, not ours. `deny_unknown_fields`
    /// catches it at the TOML layer rather than silently ignoring a setting
    /// somebody believes they have changed.
    #[test]
    fn a_misspelled_key_is_not_silently_ignored() {
        let bad = toml::from_str::<RawSettings>(r#"triggr = "vad""#);
        assert!(bad.is_err(), "a typo has to be visible, not absorbed");
    }
}
