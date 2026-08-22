//! Things that are wrong without anything having failed.
//!
//! # Why this is not an error type
//!
//! 0.7 had one type, `Problem { serious: bool }`, and used it for two different
//! situations. They look alike and behave nothing alike:
//!
//! - **A fault** is something that failed. It has a cause, it goes in a
//!   `Result`, and it is over once it is handled.
//! - **Advice** is nothing failing. Every part works; the *combination* of
//!   settings means the far end will hear the wrong thing. It has no cause, it
//!   never goes in a `Result`, and it persists until somebody changes a setting.
//!
//! Merging them is why a bug report from a translating user arrived with
//! "voice/model language mismatch" at the top while translation was working
//! perfectly: the reporting code could not tell "this broke" from "this is
//! configured oddly", so it said both in the same voice.
//!
//! # Faults do not live here
//!
//! There is deliberately no crate-wide `Fault` enum. Each module owns its own
//! error with `thiserror`, because a shared one becomes a grab bag whose
//! variants are irrelevant to most of the code matching on it — and a variant
//! nobody can trigger is indistinguishable from one nobody has triggered *yet*.
//!
//! What faults share is not a type, it is a rule: **the message names what the
//! user can do**, never only what the code was doing when it stopped.

use std::fmt;

/// Where in the interface a piece of advice is acted on.
///
/// An enum rather than a string, because "Settings → Audio" written by hand in
/// nine places drifts, and because renaming a tab should not be a search job.
/// 0.7 carried this as free text and two of them were already stale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Where {
    /// Which model recognises speech, and in what language.
    Recognition,
    /// Which voice speaks, and how.
    Voice,
    /// Whether and how speech is translated.
    Translate,
    /// Input and output devices.
    Audio,
    /// How speech is started — push to talk, automatic, or both.
    Triggers,
    /// Substitution rules: what the recogniser misheard, and what the voice
    /// says badly.
    Words,
    /// Optional downloads.
    AddOns,
    /// Everything else.
    Advanced,
    /// The installation itself: a file the build or the installer should
    /// have laid down and did not. Nothing in the settings reaches it, so
    /// there is no tab to turn to — the remedy is a reinstall or a bug
    /// report, and the interface offers the second.
    Install,
}

/// How much a piece of advice matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// The output will be worse than it could be. Worth saying once.
    Note,
    /// The far end will hear something *wrong* — a different language, a
    /// mispronunciation, or nothing at all. Worth interrupting for.
    Serious,
}

/// Something the app will do that the user probably did not intend.
///
/// `#[must_use]` on the TYPE, not just the constructors: advice that is
/// produced and then dropped is advice the user never saw, which is the exact
/// failure 0.7 shipped when `validate()` logged its repairs and moved on.
///
/// Private fields and `#[non_exhaustive]`: the only ways to make one are
/// [`Advice::note`] and [`Advice::serious`], which is tenet 1 — and here it
/// carries its weight, because those two constructors are the entire
/// vocabulary. A caller cannot invent a third severity by filling in a struct.
#[must_use = "advice that is dropped is advice the user never saw"]
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Advice {
    text: String,
    at: Where,
    severity: Severity,
}

impl Advice {
    /// The output will be worse than it could be.
    ///
    /// Reach for this when the app will still do broadly what was asked, and
    /// somebody who knows what they are doing might reasonably want it anyway.
    pub fn note<S: Into<String>>(text: S, at: Where) -> Self {
        Self {
            text: text.into(),
            at,
            severity: Severity::Note,
        }
    }

    /// The far end will hear something wrong.
    ///
    /// Reach for this when the difference is audible to the person listening
    /// and they have no way to know why — a German voice reading English, a
    /// recogniser that cannot hear the language being spoken.
    pub fn serious<S: Into<String>>(text: S, at: Where) -> Self {
        Self {
            text: text.into(),
            at,
            severity: Severity::Serious,
        }
    }

    /// The sentence shown to the user.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Which part of the interface fixes it.
    #[must_use]
    pub const fn at(&self) -> Where {
        self.at
    }

    /// How much it matters.
    #[must_use]
    pub const fn severity(&self) -> Severity {
        self.severity
    }

    /// Whether the far end will hear something wrong.
    ///
    /// A convenience with a purpose: every caller that filters advice is asking
    /// this question, and `severity() == Severity::Serious` written out nine
    /// times is nine chances to write `!=`.
    #[must_use]
    pub const fn is_serious(&self) -> bool {
        matches!(self.severity, Severity::Serious)
    }
}

impl fmt::Display for Advice {
    /// The sentence, then where to go. This is what reaches a log and a bug
    /// report, so it has to stand alone with no surrounding context.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.text, self.at)
    }
}

impl Where {
    /// The words on the tab, as a person would recognise them.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recognition => "Recognition",
            Self::Voice => "Voice",
            Self::Translate => "Translate",
            Self::Audio => "Audio",
            Self::Triggers => "Triggers",
            Self::Words => "Words",
            Self::AddOns => "Add-ons",
            Self::Advanced => "Advanced",
            Self::Install => "Installation",
        }
    }
}

impl fmt::Display for Where {
    /// The tab name a user would recognise, not the variant name.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_is_not_serious() {
        let advice = Advice::note("small is worth the extra second", Where::Recognition);
        assert_eq!(advice.severity(), Severity::Note);
        assert!(!advice.is_serious());
    }

    #[test]
    fn a_serious_one_is() {
        let advice = Advice::serious("it will mispronounce every word", Where::Voice);
        assert_eq!(advice.severity(), Severity::Serious);
        assert!(advice.is_serious());
    }

    #[test]
    fn it_keeps_what_it_was_given() {
        let advice = Advice::serious("no model for English to Japanese", Where::Translate);
        assert_eq!(advice.text(), "no model for English to Japanese");
        assert_eq!(advice.at(), Where::Translate);
    }

    /// Every piece of advice names somewhere to go. In 0.7 this was a `str`
    /// that was sometimes empty, and an empty one produced "It will mispronounce
    /// every word ()" in the settings window.
    #[test]
    fn it_reads_as_something_a_person_can_act_on() {
        let advice = Advice::serious("it will mispronounce every word", Where::Voice);
        assert_eq!(
            advice.to_string(),
            "it will mispronounce every word (Voice)"
        );
    }

    /// The location is shown to a user, so it is spelled the way the interface
    /// spells it -- not the way the variant is spelled.
    #[test]
    fn locations_read_as_tab_names() {
        assert_eq!(Where::Recognition.to_string(), "Recognition");
        assert_eq!(Where::AddOns.to_string(), "Add-ons");
        assert_eq!(Where::Triggers.to_string(), "Triggers");
    }

    /// Serious sorts above Note, so a caller can take the worst without
    /// knowing how many severities exist.
    #[test]
    fn serious_outranks_a_note() {
        assert!(Severity::Serious > Severity::Note);
    }
}
