//! Turning a combo box index into a value, and back.
//!
//! # The one thing a window can quietly get wrong
//!
//! A combo box is a list of words and a number. Everything in this file exists
//! so that the number and the word cannot come apart: **the labels are derived
//! from the values**, in the same expression, so there is no second list to
//! fall out of order with the first.
//!
//! 0.7 wrote the trigger modes out by hand in four places — `config.py`,
//! `gui.py`, `app.py` and `wizard.py` — and `STT_MODES` was never imported by
//! the interface at all. When a fifth mode was considered, four files had to
//! agree, and nothing would have said if they had not.
//!
//! # Absent is a choice too
//!
//! "System default" is the first entry of the device lists, and it is not a
//! device name — it is the absence of one. It has to be *in* the list, because
//! a list with no way to say "I don't mind" forces a choice that then breaks
//! when the machine changes.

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

use voice2tts_core::advice::Where;
use voice2tts_core::language::Language;
use voice2tts_core::modes::{ComputeType, RecognitionMode, SttDevice, TriggerMode};
use voice2tts_core::settings::TRANSLATION_CODES;
use voice2tts_core::substitutions::{Case, Match};

/// The first entry of the microphone and output lists.
pub const ANY_DEVICE: &str = "System default";

/// A closed set of values, and the words shown for them.
///
/// One type for all six pickers, because the property that matters — that the
/// word at index *n* means the value at index *n* — is the same property every
/// time, and it is worth having exactly one implementation of it.
#[derive(Debug, Clone, Copy)]
pub struct Choices<T: 'static> {
    values: &'static [T],
}

impl<T: Copy + 'static> Choices<T> {
    /// The value the user picked, or the first one if the index is nonsense.
    ///
    /// Nonsense means a window and a settings file that have come apart, which
    /// is a bug rather than a user error; the first value is chosen because
    /// every one of these lists is ordered with the safe answer first.
    #[cfg_attr(
        not(test),
        expect(
            clippy::unreachable,
            reason = "every Choices in this module is built from a non-empty const list"
        )
    )]
    pub(crate) fn at(self, index: i32) -> T {
        usize::try_from(index)
            .ok()
            .and_then(|at| self.values.get(at))
            .copied()
            .unwrap_or_else(|| {
                tracing::warn!(index, "a picker index the window should not have had");
                self.values.first().copied().unwrap_or_else(|| {
                    unreachable!(
                        "every Choices in this module is built from a non-empty list"
                    )
                })
            })
    }

    /// Where a value sits in the list, so the window can show it selected.
    pub(crate) fn index_of(self, wanted: T) -> i32
    where
        T: PartialEq,
    {
        let found = self.values.iter().position(|one| *one == wanted);
        i32::try_from(found.unwrap_or(0)).unwrap_or(0)
    }

    /// The words, in the same order as the values.
    pub(crate) fn labels(self, word: impl Fn(T) -> String) -> Vec<slint::SharedString> {
        self.values
            .iter()
            .map(|one| slint::SharedString::from(word(*one)))
            .collect()
    }
}

/// How speech is started.
pub const TRIGGERS: Choices<TriggerMode> = Choices {
    values: TriggerMode::ALL,
};

/// When recognition happens.
pub const RECOGNITIONS: Choices<RecognitionMode> = Choices {
    values: RecognitionMode::ALL,
};

/// Where the models run.
pub const DEVICES: Choices<SttDevice> = Choices {
    values: SttDevice::ALL,
};

/// At what precision.
pub const COMPUTES: Choices<ComputeType> = Choices {
    values: ComputeType::ALL,
};

/// Every language the build knows, in the order a person scans a list.
pub const LANGUAGES: Choices<Language> = Choices {
    values: Language::ALL,
};

/// How a substitution rule finds its text.
pub const MATCHES: Choices<Match> = Choices { values: Match::ALL };

/// The words for the three ways of translating.
///
/// Not a `Choices`, because [`voice2tts_core::settings::Translation`] carries
/// its languages and so cannot be a bare list of values. The order here is the
/// order the window shows and the order [`method_at`] reads back.
pub const METHODS: [&str; 3] = [
    "Not translated",
    "Translated by downloaded models",
    "Translated into English by the recogniser",
];

/// The settings-file word for the method at this index.
///
/// Read straight out of [`TRANSLATION_CODES`], which is `core`'s own table in
/// the same order as [`METHODS`] — so the word written to the file is, by
/// construction, a word [`voice2tts_core::settings::RawSettings::parse`]
/// accepts. Until this shared table the same three words were spelled here a
/// second time, where nothing could notice them drift.
pub fn method_at(index: i32) -> &'static str {
    usize::try_from(index)
        .ok()
        .and_then(|at| TRANSLATION_CODES.get(at))
        .copied()
        .unwrap_or(TRANSLATION_CODES[0])
}

/// Where a method sits in [`METHODS`].
///
/// Anything unrecognised is "not translated", which is the answer that cannot
/// surprise anybody: a file naming a method this build has never heard of has
/// already produced advice in [`voice2tts_core::settings`], and the window
/// should show the safe state rather than an arbitrary one.
pub fn method_index(word: &str) -> i32 {
    TRANSLATION_CODES
        .iter()
        .position(|code| *code == word)
        .and_then(|at| i32::try_from(at).ok())
        .unwrap_or(0)
}

/// Whether the method at this index stores a target language.
///
/// Only the model chain does: the recogniser can only produce English, and
/// "off" has no far end. Named here, beside the tables, so the window's one
/// use of the distinction is not a magic index in the save path.
pub fn method_needs_target(index: i32) -> bool {
    method_at(index) == "models"
}

/// The word shown for one way of matching.
pub const fn match_word(kind: Match) -> &'static str {
    match kind {
        Match::Words => "whole words",
        Match::Anywhere => "anywhere",
        Match::Regex => "regular expression",
    }
}

/// Whether a rule ignores case, as the checkbox sees it.
pub const fn case_is_ignored(case: Case) -> bool {
    matches!(case, Case::Ignore)
}

/// The checkbox, back into a value.
pub const fn case_from(ignored: bool) -> Case {
    if ignored { Case::Ignore } else { Case::Respect }
}

/// Which tab a piece of advice is acted on, or `None` when no tab reaches it.
///
/// `None` is [`Where::Install`]: a file the build should have laid down. The
/// window shows no Fix button for that -- a button that turned to a tab where
/// nothing could be done was the espeak-data bug -- and offers the bug
/// report instead.
#[must_use]
pub const fn tab_for(at: Where) -> Option<&'static str> {
    match at {
        Where::Triggers => Some("Speaking"),
        Where::Translate => Some("Translation"),
        Where::Voice => Some("Voice"),
        Where::Recognition => Some("Recognition"),
        // Optional downloads have a page of their own now.
        Where::AddOns => Some("Models"),
        Where::Audio => Some("Devices"),
        Where::Words => Some("Rules"),
        Where::Advanced => Some("Advanced"),
        Where::Install => None,
    }
}

/// The tabs, in the order `window.slint` declares them.
///
/// Written here so that [`tab_index`] can turn a title into the number the
/// window wants, and so the test below can prove every [`Where`] names one
/// that exists.
pub const TABS: [&str; 9] = [
    "Speak",
    "Speaking",
    "Translation",
    "Voice",
    "Recognition",
    "Devices",
    "Rules",
    "Models",
    "Advanced",
];

/// Which tab a title is.
pub fn tab_index(title: &str) -> i32 {
    let found = TABS.iter().position(|one| *one == title).unwrap_or(0);
    i32::try_from(found).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The property the whole module exists for: the word at index *n* means
    /// the value at index *n*, for every list, in both directions.
    #[test]
    fn every_picker_reads_back_what_it_showed() {
        for one in TriggerMode::ALL {
            assert_eq!(TRIGGERS.at(TRIGGERS.index_of(*one)), *one);
        }
        for one in RecognitionMode::ALL {
            assert_eq!(RECOGNITIONS.at(RECOGNITIONS.index_of(*one)), *one);
        }
        for one in SttDevice::ALL {
            assert_eq!(DEVICES.at(DEVICES.index_of(*one)), *one);
        }
        for one in ComputeType::ALL {
            assert_eq!(COMPUTES.at(COMPUTES.index_of(*one)), *one);
        }
        for one in Language::ALL {
            assert_eq!(LANGUAGES.at(LANGUAGES.index_of(*one)), *one);
        }
        for one in Match::ALL {
            assert_eq!(MATCHES.at(MATCHES.index_of(*one)), *one);
        }
    }

    /// The translation words round-trip through `core`'s own parser: what the
    /// window writes for index *n* is what the file parser reads back as the
    /// method at index *n*. This is the drift the shared table exists to
    /// prevent, proved across the crate boundary.
    #[test]
    fn every_translation_word_survives_a_real_parse() {
        use voice2tts_core::settings::{RawSettings, Translation};

        for (index, _word) in TRANSLATION_CODES.iter().enumerate() {
            let at = i32::try_from(index).unwrap_or(0);
            let mut raw = RawSettings::default();
            raw.translate = Some(method_at(at).to_owned());
            if method_needs_target(at) {
                raw.target = Some("de".to_owned());
            }
            // The round-trip below is the whole proof: a word the parser
            // did not recognise falls back to Off, and the index comparison
            // catches it. (Advice is not asserted empty -- a legitimate note
            // like "English into English" can ride along.)
            let (settings, _advice) = raw.parse();
            let read_back = match settings.translation() {
                Translation::Off => 0,
                Translation::Models { .. } => 1,
                Translation::Recogniser { .. } => 2,
            };
            assert_eq!(read_back, index, "index {index} did not round-trip");
        }
    }

    /// A window that has come apart from the settings must not pick a value at
    /// random. Every list is ordered with the safe answer first.
    #[test]
    fn an_impossible_index_takes_the_first_value() {
        assert_eq!(TRIGGERS.at(-1), TriggerMode::Ptt);
        assert_eq!(TRIGGERS.at(9999), TriggerMode::Ptt);
        assert_eq!(RECOGNITIONS.at(-4), RecognitionMode::Sentence);
    }

    /// There is one label per value, always. A list of five words for four
    /// values is how a picker comes to mean something it does not say.
    #[test]
    fn there_is_exactly_one_word_per_value() {
        assert_eq!(
            TRIGGERS.labels(|one| one.as_str().to_owned()).len(),
            TriggerMode::ALL.len()
        );
        assert_eq!(
            LANGUAGES.labels(|one| one.name().to_owned()).len(),
            Language::ALL.len()
        );
        assert_eq!(METHODS.len(), 3, "three ways of translating, no more");
    }

    /// `method_index` is written out by hand because a `const fn` cannot match
    /// on a string. This is the test that keeps it honest.
    #[test]
    fn a_translation_method_survives_the_round_trip() {
        for index in 0_i32..3 {
            assert_eq!(method_index(method_at(index)), index, "{index}");
        }
        assert_eq!(method_index("nonsense"), 0, "anything unknown is off");
    }

    /// Advice names the tab that fixes it. A name that is not a tab is a Fix
    /// button that goes nowhere, which is worse than no button.
    #[test]
    fn every_piece_of_advice_names_a_tab_that_exists() {
        for at in [
            Where::Recognition,
            Where::Voice,
            Where::Translate,
            Where::Audio,
            Where::Triggers,
            Where::Words,
            Where::AddOns,
            Where::Advanced,
        ] {
            let title = tab_for(at).unwrap_or_else(|| panic!("{at:?} names no tab"));
            assert!(
                TABS.contains(&title),
                "{at:?} names {title}, which is not a tab"
            );
            assert!(
                tab_index(title) > 0,
                "{title} resolved to the Speak tab, which fixes nothing"
            );
        }
        // And the one that names no tab says so, rather than pointing at a
        // tab where nothing can be done.
        assert_eq!(tab_for(Where::Install), None);
    }
}
