//! The languages this build knows about.
//!
//! Rung 1 of the ladder in [`crate::units`]: a closed, known set, so it is an
//! enum and not a validated string. The consequence is worth stating plainly —
//! **a language code that does not exist cannot be constructed**, so no part of
//! the app has to handle one, and no settings file can smuggle one in.
//!
//! # The distinction that matters more than the codes
//!
//! Three bugs in 0.7 came from confusing *the language being spoken into the
//! microphone* with *the language the voice will be reading aloud*. They are
//! both `str` there, both often `"en"`, and passing one where the other was
//! meant compiles perfectly in Python and produces a Japanese voice being told
//! it is not English.
//!
//! [`Heard`] and [`Spoken`] are different types. The mistake does not compile.
//!
//! # Which languages
//!
//! The twenty OPUS-MT publishes usable pairs for, which is the set 0.7 offered
//! in its picker. A Piper voice may exist for a language not listed here; that
//! is a reason to add a variant, not a reason to accept arbitrary strings.

use std::fmt;

use crate::modes::UnknownValue;

/// A language the app can work with.
///
/// Codes are ISO 639-1, and they are what appears in a settings file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Language {
    /// Arabic
    Arabic,
    /// Czech
    Czech,
    /// Danish
    Danish,
    /// Dutch
    Dutch,
    /// English
    English,
    /// Finnish
    Finnish,
    /// French
    French,
    /// German
    German,
    /// Hindi
    Hindi,
    /// Italian
    Italian,
    /// Japanese
    Japanese,
    /// Korean
    Korean,
    /// Polish
    Polish,
    /// Portuguese
    Portuguese,
    /// Russian
    Russian,
    /// Spanish
    Spanish,
    /// Swedish
    Swedish,
    /// Turkish
    Turkish,
    /// Ukrainian
    Ukrainian,
    /// Chinese
    Chinese,
}

/// The language going *into* the microphone.
///
/// A newtype rather than a bare [`Language`] because the whole point is that it
/// cannot be passed where [`Spoken`] belongs. It costs one wrapper and removes
/// an entire class of bug.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Heard(Language);

/// The language the voice will actually be reading aloud.
///
/// Not the same as the translation target: with translation on and no model for
/// the pair, the text reaching the voice is still in the *source* language.
/// Following the target there is what produced English read in a German accent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Spoken(Language);

/// Pair every language with its code and its name, once.
///
/// The three lists have to agree — a code that parses to a variant whose name
/// belongs to a different language is exactly the kind of quiet wrongness this
/// module exists to prevent — so they are written once and the rest is derived.
macro_rules! languages {
    ($($variant:ident => $code:literal, $name:literal);+ $(;)?) => {
        impl Language {
            /// Every language, in the order a picker should offer them.
            ///
            /// Alphabetical by English name, which is what a person scanning a
            /// list expects — not by code, which would put Chinese at the
            /// bottom under `zh`.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Every code, for an error message or a combo box.
            pub const CODES: &'static [&'static str] = &[$($code),+];

            /// The ISO 639-1 code, as it appears in a settings file and in a
            /// model directory name like `en_de`.
            #[must_use]
            pub const fn code(self) -> &'static str {
                match self {
                    $(Self::$variant => $code),+
                }
            }

            /// The name to show a person.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }

            /// Read a code from a settings file or a model directory name.
            ///
            /// Case- and space-insensitive. A code this build does not know is
            /// an error, never a silent fall back to English — falling back
            /// quietly is how a settings file could claim a language the build
            /// could not speak while the window showed it selected.
            ///
            /// # Errors
            ///
            /// [`UnknownValue`] when the text is not one of [`Self::CODES`].
            pub fn parse(text: &str) -> Result<Self, UnknownValue> {
                let trimmed = text.trim();
                let wanted = trimmed.to_lowercase();
                match wanted.as_str() {
                    $($code => Ok(Self::$variant),)+
                    _ => Err(UnknownValue::new(trimmed, Self::CODES)),
                }
            }
        }
    };
}

languages! {
    Arabic     => "ar", "Arabic";
    Czech      => "cs", "Czech";
    Danish     => "da", "Danish";
    Dutch      => "nl", "Dutch";
    English    => "en", "English";
    Finnish    => "fi", "Finnish";
    French     => "fr", "French";
    German     => "de", "German";
    Hindi      => "hi", "Hindi";
    Italian    => "it", "Italian";
    Japanese   => "ja", "Japanese";
    Korean     => "ko", "Korean";
    Polish     => "pl", "Polish";
    Portuguese => "pt", "Portuguese";
    Russian    => "ru", "Russian";
    Spanish    => "es", "Spanish";
    Swedish    => "sv", "Swedish";
    Turkish    => "tr", "Turkish";
    Ukrainian  => "uk", "Ukrainian";
    Chinese    => "zh", "Chinese";
}

impl Language {
    /// Whether this language needs a phonemizer other than espeak-ng.
    ///
    /// Japanese is the one that does, and `jpreprocess` provides it — compiled
    /// into the binary, so unlike 0.7 the answer is never "yes, and it is not
    /// installed, and you will find out one utterance at a time".
    #[must_use]
    pub const fn needs_open_jtalk(self) -> bool {
        matches!(self, Self::Japanese)
    }
}

impl Default for Language {
    /// English. Not a claim about the user, just the language the bundled
    /// recognition model understands.
    fn default() -> Self {
        Self::English
    }
}

impl fmt::Display for Language {
    /// The name, not the code. This is what reaches a sentence a user reads.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Heard {
    /// What the recogniser is being asked to understand.
    #[must_use]
    pub const fn new(language: Language) -> Self {
        Self(language)
    }

    /// The language itself, once the distinction has done its job.
    #[must_use]
    pub const fn language(self) -> Language {
        self.0
    }
}

impl Spoken {
    /// What the voice will be reading aloud.
    #[must_use]
    pub const fn new(language: Language) -> Self {
        Self(language)
    }

    /// The language itself, once the distinction has done its job.
    #[must_use]
    pub const fn language(self) -> Language {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_the_ones_in_model_names() {
        assert_eq!(Language::English.code(), "en");
        assert_eq!(Language::German.code(), "de");
        assert_eq!(Language::Japanese.code(), "ja");
        assert_eq!(Language::Chinese.code(), "zh");
    }

    #[test]
    fn reads_back_every_code_it_writes() {
        for language in Language::ALL {
            assert_eq!(Language::parse(language.code()), Ok(*language));
        }
    }

    #[test]
    fn forgives_case_and_space() {
        assert_eq!(Language::parse("  JA "), Ok(Language::Japanese));
    }

    /// A code we cannot speak is an error the user is told about.
    #[test]
    fn refuses_a_language_this_build_does_not_have() {
        let refused = Language::parse("xx").expect_err("xx is not a language we support");
        assert_eq!(refused.found(), "xx");
        assert!(refused.expected().contains(&"en"), "{refused:?}");
    }

    /// Names are what a sentence reads, codes are what a file stores. Mixing
    /// them gives "it will mispronounce every word in de", which 0.7 shipped.
    #[test]
    fn names_are_for_people_and_codes_are_for_files() {
        assert_eq!(Language::German.name(), "German");
        assert_eq!(Language::German.to_string(), "German");
        assert_ne!(Language::German.to_string(), Language::German.code());
    }

    #[test]
    fn japanese_is_the_one_that_needs_open_jtalk() {
        assert!(Language::Japanese.needs_open_jtalk());
        for language in Language::ALL.iter().filter(|l| **l != Language::Japanese) {
            assert!(
                !language.needs_open_jtalk(),
                "{language:?} should not need it"
            );
        }
    }

    /// The guard the whole module exists for. If this ever compiles with the
    /// two swapped, the 0.7 bug is back.
    #[test]
    fn heard_and_spoken_do_not_mix() {
        let heard = Heard::new(Language::English);
        let spoken = Spoken::new(Language::Japanese);
        assert_eq!(heard.language(), Language::English);
        assert_eq!(spoken.language(), Language::Japanese);

        // This is the line that must NOT compile, and there is no test that can
        // assert that -- only a reviewer, and the type system:
        //     let _: Spoken = heard;
    }

    #[test]
    fn every_language_is_listed_once() {
        let mut seen = std::collections::HashSet::new();
        for language in Language::ALL {
            assert!(seen.insert(language.code()), "{language:?} is listed twice");
        }
        assert_eq!(seen.len(), 20, "twenty is what OPUS-MT publishes pairs for");
    }
}
