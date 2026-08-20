//! Every closed set of settings values, as a type rather than a string.
//!
//! Ported from `legacy/voice2tts/modes.py`, which exists because three bugs in
//! a row came from modes being strings. The worst was a genuine collision:
//! `plan.TRANSLATE` and `stt.task == "translate"` were the same literal with
//! *opposite* meanings, so anything comparing the two got the answer backwards.
//!
//! In Python those enums were a convention held in place by mypy. Here they are
//! the type, and `clippy::wildcard_enum_match_arm` is denied at the workspace
//! level, so adding a variant breaks the build at every site that ignores it.
//! That is the whole reason for the rewrite in one sentence.
//!
//! # The values are load-bearing
//!
//! The strings below are what 0.7 wrote into `config.toml`, and 0.8 reads the
//! same file. Changing one silently invalidates every config in the wild.
//!
//! # Not here
//!
//! How translation happens is a mode too, but its variants carry data (a route,
//! a target language), which makes it a settings type rather than a plain
//! closed set. It lives with the settings, so that "translation is on but there
//! is no model for the pair" cannot be written down at all.

use serde::{Deserialize, Serialize};

/// A value that came out of a settings file and is not one this build knows.
///
/// Carries the offending text and what was expected, because the message the
/// user sees has to name both — "unknown mode" on its own is not something
/// anybody can act on.
///
/// `#[non_exhaustive]` and private fields are tenet 1: the only way to make one
/// is [`UnknownValue::new`], so a caller cannot assemble a half-filled error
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
    pub fn new(_found: &str, _expected: &'static [&'static str]) -> Self {
        todo!("store the two; see the tests at the bottom of this module")
    }

    /// Exactly what the file said, quoted back to the user.
    #[must_use]
    pub fn found(&self) -> &str {
        todo!("return the stored text")
    }

    /// Every value this build would have accepted, in the order to offer them.
    #[must_use]
    pub fn expected(&self) -> &'static [&'static str] {
        todo!("return the stored slice")
    }
}

/// How the app decides you have started talking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TriggerMode {
    /// Hold, or latch, a key.
    Ptt,
    /// Listen continuously and detect speech.
    Vad,
    /// Either one starts a capture.
    Both,
}

/// When recognition happens. A genuine choice, not a tuning knob.
///
/// 0.6.1 tried to have both at once by cutting continuous speech into segments.
/// It cut mid-thought and the app talked over itself; it was reverted. The two
/// behaviours want different things, so they are offered as different modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RecognitionMode {
    /// Wait for a pause, then recognise the whole utterance. Best words, whole
    /// sentences, natural intonation. The delay is however long they talk.
    Sentence,
    /// Recognise while they are still speaking and say each phrase as it
    /// settles. Much lower typical delay, at the cost of roughly half a core
    /// for as long as anyone is talking.
    Streaming,
}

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

/// Widget appearance. `Native` leaves the platform's own widgets untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    /// Whatever the desktop does by default.
    Native,
    /// Light, regardless of the desktop.
    Light,
    /// Dark, regardless of the desktop.
    Dark,
}

/// Where recognition runs. `Auto` picks the GPU when it is genuinely usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SttDevice {
    /// CUDA when it loads, CPU otherwise.
    Auto,
    /// CUDA, and say so loudly if it is not there.
    Cuda,
    /// CPU, even on a machine with a GPU.
    Cpu,
}

/// `CTranslate2` quantisation. `Auto` is float16 on CUDA, int8 on CPU.
///
/// These names are `CTranslate2`'s, not ours: an unrecognised one reaches the
/// model loader and fails there, with a message about nothing the user typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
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

// ---------------------------------------------------------------------------
// Behaviour. Declarations above are the design; these are yours to fill in.
//
// The tests below say what each one has to do. They fail until then, which is
// the point — a `todo!()` with a red test beside it is a specification, and an
// empty function with a green test is a lie.
// ---------------------------------------------------------------------------

impl TriggerMode {
    /// Every legal value, in the order the settings window should offer them.
    ///
    /// The first is the default. Kept as a constant rather than derived,
    /// because the alternative is a macro and this is three variants — but see
    /// the test that guards it going stale.
    pub const ALL: &'static [Self] = &[Self::Ptt, Self::Vad, Self::Both];

    /// The string this writes into `config.toml`.
    ///
    /// Must agree with the `serde(rename_all = "lowercase")` above: the file is
    /// shared with 0.7, and two spellings of one value is the bug class this
    /// module exists to prevent.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        todo!("return the config.toml spelling; see the round-trip test")
    }

    /// Read a value from a settings file.
    ///
    /// Tolerant of case and surrounding space, because a human may have edited
    /// the file. Intolerant of anything else: an unrecognised value is an
    /// error the user gets told about, never a silent fall back to the default.
    /// Falling back quietly is how a config could claim a mode the build did
    /// not have while the settings window showed it ticked.
    ///
    /// # Errors
    ///
    /// [`UnknownValue`] when the text is not one of [`Self::ALL`].
    pub fn parse(_text: &str) -> Result<Self, UnknownValue> {
        todo!("case- and space-insensitive lookup over ALL; see the tests")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spelling in the file is the contract with 0.7, which is still
    /// installed on the machines we care about. Break this and a user who
    /// switches back loses their settings.
    #[test]
    fn writes_the_spellings_zero_seven_wrote() {
        assert_eq!(TriggerMode::Ptt.as_str(), "ptt");
        assert_eq!(TriggerMode::Vad.as_str(), "vad");
        assert_eq!(TriggerMode::Both.as_str(), "both");
    }

    #[test]
    fn reads_back_what_it_writes() {
        for mode in TriggerMode::ALL {
            assert_eq!(TriggerMode::parse(mode.as_str()), Ok(*mode));
        }
    }

    /// A hand-edited file is the case this tolerance exists for.
    #[test]
    fn forgives_case_and_space() {
        assert_eq!(TriggerMode::parse("  VAD "), Ok(TriggerMode::Vad));
        assert_eq!(TriggerMode::parse("Both"), Ok(TriggerMode::Both));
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

    /// `ALL` is written by hand, so this is what stops it going stale when a
    /// variant is added. It cannot count variants — nothing can, without a
    /// derive macro — but it can prove every entry is distinct and parses,
    /// which catches a copy-paste and an omission that shifts the default.
    #[test]
    fn every_listed_mode_is_distinct_and_real() {
        let mut seen = std::collections::HashSet::new();
        for mode in TriggerMode::ALL {
            assert!(seen.insert(mode.as_str()), "{mode:?} is listed twice");
        }
        assert_eq!(
            TriggerMode::ALL[0],
            TriggerMode::Ptt,
            "the first is the default"
        );
    }

    /// serde is what actually reads the file; `as_str` is what the interface
    /// shows. If those two ever disagree the config round-trip breaks in a way
    /// no single-sided test would notice.
    #[test]
    fn serde_and_as_str_agree() {
        for mode in TriggerMode::ALL {
            let written =
                toml::to_string(&Wrapper { mode: *mode }).expect("a mode serialises");
            assert!(
                written.contains(mode.as_str()),
                "serde wrote {written:?}, as_str says {:?}",
                mode.as_str()
            );
        }
    }

    #[derive(Serialize)]
    struct Wrapper {
        mode: TriggerMode,
    }
}
