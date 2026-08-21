//! Every closed set of settings values, as a type rather than a string.
//!
//! Ported from `legacy/voice2tts/modes.py`, which exists because three bugs in
//! a row came from modes being strings. The worst was a genuine collision:
//! `plan.TRANSLATE` and `stt.task == "translate"` were the same literal with
//! *opposite* meanings, so anything comparing the two got the answer backwards.
//!
//! In Python those enums were a convention held in place by mypy. Here they are
//! the type, and `clippy::wildcard_enum_match_arm` is forbidden at the
//! workspace level, so adding a variant breaks the build at every site that
//! ignores it. That is the whole reason for the rewrite in one sentence.
//!
//! # The values are load-bearing
//!
//! Each one is what gets written into the settings file. Changing a spelling
//! silently invalidates every settings file in the wild.
//!
//! # Not here
//!
//! How translation happens is a mode too, but its variants carry data (a source
//! and sometimes a target), which makes it a settings type rather than a plain
//! closed set. It lives in [`crate::settings`], so that "translating with no
//! target" cannot be written down at all.

use std::fmt;

use serde::{Deserialize, Serialize};

/// A value that came out of a settings file and is not one this build knows.
///
/// Carries the offending text and what was expected, because the message the
/// user sees has to name both — "unknown mode" on its own is not something
/// anybody can act on.
///
/// `#[non_exhaustive]` and private fields are principle 1: the only way to make
/// one is [`UnknownValue::new`], so a caller cannot assemble a half-filled error
/// that reads as though it knew what it wanted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{found:?} is not one of: {}", .expected.join(", "))]
#[non_exhaustive]
pub struct UnknownValue {
    found: String,
    expected: &'static [&'static str],
}

impl UnknownValue {
    /// Record a value the settings file offered and this build does not have.
    ///
    /// `expected` is the slice rather than a joined string on purpose: the
    /// interface wants the values one at a time to offer them, and the log
    /// wants them joined. Joining early throws away the only structure there
    /// was, and every caller then re-splits it.
    #[must_use]
    pub fn new(found: &str, expected: &'static [&'static str]) -> Self {
        Self {
            found: found.to_owned(),
            expected,
        }
    }

    /// Exactly what the file said, quoted back to the user.
    #[must_use]
    pub fn found(&self) -> &str {
        &self.found
    }

    /// Every value this build would have accepted, in the order to offer them.
    #[must_use]
    pub const fn expected(&self) -> &'static [&'static str] {
        self.expected
    }
}

/// Generate the settings-file behaviour shared by every plain mode enum.
///
/// Five enums need exactly the same four things — the list of values, their
/// spellings, a tolerant parser and `Display`. Writing that out five times is
/// five chances for one of them to drift, and drift between a parser and a
/// writer is precisely the bug class this module exists to prevent.
///
/// The macro is deliberately small and generates nothing surprising: read one
/// expansion and you have read all five.
macro_rules! coded_enum {
    ($name:ident { $($variant:ident => $code:literal),+ $(,)? }) => {
        impl $name {
            /// Every legal value, in the order a picker should offer them.
            ///
            /// The first is the default.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Every legal spelling, for an error message or a combo box.
            pub const CODES: &'static [&'static str] = &[$($code),+];

            /// The spelling this writes into the settings file.
            ///
            /// This is also what `Serialize` writes and what `Deserialize`
            /// reads, so the two cannot drift apart.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $code),+
                }
            }

            /// Read a value from a settings file.
            ///
            /// Tolerant of case and surrounding space, because a human may have
            /// edited the file. Intolerant of anything else: an unrecognised
            /// value is an error the user gets told about, never a silent fall
            /// back to the default. Falling back quietly is how a settings file
            /// could claim a mode the build did not have while the window
            /// showed it selected.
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

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl Default for $name {
            /// The first value, which is the one a fresh install gets.
            fn default() -> Self {
                Self::ALL[0]
            }
        }

        // serde goes through `as_str` and `parse` rather than through
        // `rename_all`. Two spellings of one value is the bug this module
        // exists to prevent, and a derive gives exactly that: `rename_all =
        // "lowercase"` turns `Int8Float16` into `int8float16` while `as_str`
        // says `int8_float16`, and nothing but a test notices. Deriving from
        // the one list makes them unable to disagree.
        impl Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let text = String::deserialize(d)?;
                Self::parse(&text).map_err(serde::de::Error::custom)
            }
        }
    };
}

/// How the app decides you have started talking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriggerMode {
    /// Hold, or latch, a key.
    Ptt,
    /// Listen continuously and detect speech.
    Vad,
    /// Either one starts a capture.
    Both,
}

coded_enum!(TriggerMode {
    Ptt => "ptt",
    Vad => "vad",
    Both => "both",
});

impl TriggerMode {
    /// Whether speech can start without a key being held.
    ///
    /// Streaming recognition needs this: it has to know when speech *starts*,
    /// and push-to-talk only hands over a finished recording.
    #[must_use]
    pub const fn detects_speech(self) -> bool {
        match self {
            Self::Vad | Self::Both => true,
            Self::Ptt => false,
        }
    }

    /// Whether a key is bound to start a capture.
    #[must_use]
    pub const fn uses_hotkey(self) -> bool {
        match self {
            Self::Ptt | Self::Both => true,
            Self::Vad => false,
        }
    }
}

/// When recognition happens. A genuine choice, not a tuning knob.
///
/// 0.6.1 tried to have both at once by cutting continuous speech into segments.
/// It cut mid-thought and the app talked over itself; it was reverted. The two
/// behaviours want different things, so they are offered as different modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecognitionMode {
    /// Wait for a pause, then recognise the whole utterance. Best words, whole
    /// sentences, natural intonation. The delay is however long they talk.
    Sentence,
    /// Recognise while they are still speaking and say each phrase as it
    /// settles. Much lower typical delay, at the cost of roughly half a core
    /// for as long as anyone is talking.
    Streaming,
}

coded_enum!(RecognitionMode {
    Sentence => "sentence",
    Streaming => "streaming",
});

/// What we ask the recogniser for.
///
/// Derived from how translation happens, never stored — storing it beside the
/// other translation setting is what let the two disagree, and produce English
/// while every report said German.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WhisperTask {
    /// Emit what was said, in the language it was said in.
    Transcribe,
    /// Emit English, whatever was said. One forward pass, a different token.
    Translate,
}

impl WhisperTask {
    /// The word `CTranslate2` expects.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

impl fmt::Display for WhisperTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Widget appearance. `Native` leaves the platform's own widgets untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Theme {
    /// Whatever the desktop does by default.
    Native,
    /// Light, regardless of the desktop.
    Light,
    /// Dark, regardless of the desktop.
    Dark,
}

coded_enum!(Theme {
    Native => "native",
    Light => "light",
    Dark => "dark",
});

/// Where recognition runs. `Auto` picks the GPU when it is genuinely usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SttDevice {
    /// CUDA when it loads, CPU otherwise.
    Auto,
    /// CUDA, and say so loudly if it is not there.
    Cuda,
    /// CPU, even on a machine with a GPU.
    Cpu,
}

coded_enum!(SttDevice {
    Auto => "auto",
    Cuda => "cuda",
    Cpu => "cpu",
});

/// `CTranslate2` quantisation. `Auto` is float16 on CUDA, int8 on CPU.
///
/// These names are `CTranslate2`'s, not ours: an unrecognised one reaches the
/// model loader and fails there, with a message about nothing the user typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeType {
    /// Chosen from the device.
    Auto,
    /// 8-bit. The CPU default.
    Int8,
    /// 8-bit weights, 16-bit compute.
    Int8Float16,
    /// 16-bit. The CUDA default.
    Float16,
    /// Full precision. Slow, and rarely what anyone wants.
    Float32,
}

coded_enum!(ComputeType {
    Auto => "auto",
    Int8 => "int8",
    Int8Float16 => "int8_float16",
    Float16 => "float16",
    Float32 => "float32",
});

#[cfg(test)]
mod tests {
    use super::*;

    /// The spelling in the file is the contract with every settings file
    /// already on disk. Break this and a user loses their settings.
    #[test]
    fn writes_the_spellings_the_file_holds() {
        assert_eq!(TriggerMode::Ptt.as_str(), "ptt");
        assert_eq!(TriggerMode::Vad.as_str(), "vad");
        assert_eq!(TriggerMode::Both.as_str(), "both");
        assert_eq!(RecognitionMode::Streaming.as_str(), "streaming");
        assert_eq!(ComputeType::Int8Float16.as_str(), "int8_float16");
    }

    #[test]
    fn reads_back_what_it_writes() {
        for mode in TriggerMode::ALL {
            assert_eq!(TriggerMode::parse(mode.as_str()), Ok(*mode));
        }
        for mode in RecognitionMode::ALL {
            assert_eq!(RecognitionMode::parse(mode.as_str()), Ok(*mode));
        }
        for mode in ComputeType::ALL {
            assert_eq!(ComputeType::parse(mode.as_str()), Ok(*mode));
        }
    }

    /// A hand-edited file is the case this tolerance exists for.
    #[test]
    fn forgives_case_and_space() {
        assert_eq!(TriggerMode::parse("  VAD "), Ok(TriggerMode::Vad));
        assert_eq!(TriggerMode::parse("Both"), Ok(TriggerMode::Both));
        assert_eq!(Theme::parse("DARK"), Ok(Theme::Dark));
    }

    /// Silence here is the bug. The caller has to be able to tell the user
    /// what was wrong and what the choices are.
    #[test]
    fn refuses_anything_else_and_says_what_it_wanted() {
        let refused = TriggerMode::parse("telepathy").expect_err("should refuse");
        assert_eq!(
            refused.found(),
            "telepathy",
            "quote back what the file said"
        );
        assert!(
            refused.expected().contains(&"ptt"),
            "the message has to name the choices: {refused:?}"
        );
        assert!(refused.expected().contains(&"vad"), "{refused:?}");
    }

    /// The rendered message is what a user actually sees, so it is worth a test
    /// of its own — the fields being right does not mean the sentence is.
    #[test]
    fn reads_as_a_sentence_someone_can_act_on() {
        let refused = UnknownValue::new("telepathy", &["ptt", "vad", "both"]);
        assert_eq!(
            refused.to_string(),
            r#""telepathy" is not one of: ptt, vad, both"#
        );
    }

    /// `ALL` is generated from the same list as `as_str`, so they cannot drift
    /// — but a duplicated spelling would still slip through, and the first
    /// entry being the default is load-bearing.
    #[test]
    fn every_listed_mode_is_distinct_and_the_first_is_the_default() {
        let mut seen = std::collections::HashSet::new();
        for mode in TriggerMode::ALL {
            assert!(seen.insert(mode.as_str()), "{mode:?} is listed twice");
        }
        assert_eq!(TriggerMode::ALL[0], TriggerMode::Ptt);
        assert_eq!(TriggerMode::default(), TriggerMode::Ptt);
        assert_eq!(RecognitionMode::default(), RecognitionMode::Sentence);
    }

    /// serde is what actually reads the file; `as_str` is what the interface
    /// shows. If those two ever disagree the settings round-trip breaks in a
    /// way no single-sided test would notice.
    #[test]
    fn serde_and_as_str_agree() {
        #[derive(Serialize)]
        struct Wrapper {
            mode: TriggerMode,
            recognition: RecognitionMode,
            compute: ComputeType,
        }

        let written = toml::to_string(&Wrapper {
            mode: TriggerMode::Both,
            recognition: RecognitionMode::Streaming,
            compute: ComputeType::Int8Float16,
        })
        .expect("a mode serialises");

        assert!(written.contains(TriggerMode::Both.as_str()), "{written}");
        assert!(
            written.contains(RecognitionMode::Streaming.as_str()),
            "{written}"
        );
        assert!(
            written.contains(ComputeType::Int8Float16.as_str()),
            "{written}"
        );
    }

    /// Streaming needs to know when speech *starts*, which is what these two
    /// answer. Getting them backwards is how streaming under push-to-talk came
    /// to be accepted and then do nothing.
    #[test]
    fn triggers_know_whether_they_detect_speech() {
        assert!(!TriggerMode::Ptt.detects_speech());
        assert!(TriggerMode::Vad.detects_speech());
        assert!(TriggerMode::Both.detects_speech());

        assert!(TriggerMode::Ptt.uses_hotkey());
        assert!(!TriggerMode::Vad.uses_hotkey());
        assert!(TriggerMode::Both.uses_hotkey());
    }
}
