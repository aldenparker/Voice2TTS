//! Rewriting text between recognition and speech.
//!
//! Two problems. The recogniser mishears names, gamertags and jargon it has
//! never seen, always in the same way — so a rule fixes it permanently instead
//! of every time. And a voice pronounces some spellings badly, where writing
//! the word out phonetically is the only cure.
//!
//! # Two lists, because translation sits between them
//!
//! Source rules fix what the recogniser misheard. They correct the words that
//! were actually said, so they run **before** translation — otherwise the
//! translator faithfully carries the mistake across.
//!
//! Target rules fix what the voice says badly. Pronunciation is a property of
//! the output language, so an English list applied to German output is
//! nonsense.
//!
//! With translation off the two run back to back over the same text, which is
//! what one list always did.
//!
//! # What is a type here that was a bool in 0.7
//!
//! 0.7's rule had `regex: bool` **and** `whole_word: bool`, and whole-word was
//! silently ignored when regex was set — a combination the interface let you
//! tick and the engine did not honour. [`Match`] is one enum with three
//! variants, so the pair that meant nothing cannot be written down.
//!
//! # Why this is allowed in `core`
//!
//! `regex` is pure computation. It reads nothing, opens nothing, and the crate
//! has no backreferences in patterns by construction, so a rule somebody typed
//! cannot be made to run in exponential time.

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::advice::{Advice, Where};

/// A pathological list would be paid for on every utterance.
const MAX_RULES: usize = 500;

/// How a pattern is matched against the text.
///
/// One enum where 0.7 had two independent bools whose fourth combination was
/// meaningless. Whole-word matching is the default because a substring rule is
/// almost always a mistake: replacing `al` mauls "also", "always" and "metal".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Match {
    /// Literal text, matched only as a whole word. What almost everyone wants.
    #[default]
    Words,
    /// Literal text, matched anywhere, including inside a longer word.
    Anywhere,
    /// A regular expression, used exactly as written.
    Regex,
}

impl Match {
    /// Every way of matching, in the order a picker should offer them.
    ///
    /// Safest first: whole words is what almost everybody wants, and a regular
    /// expression is what somebody reaches for on purpose.
    ///
    /// Hand-written, and the reason that is safe is
    /// `clippy::wildcard_enum_match_arm`: every `match` over this enum in the
    /// tree is exhaustive, so adding a variant breaks the build at each of
    /// them, and the test below counts what is here.
    pub const ALL: &'static [Self] = &[Self::Words, Self::Anywhere, Self::Regex];
}

/// Whether capitalisation has to agree.
///
/// An enum rather than a bool because `Rule` already spends its one permitted
/// bool on `enabled`, and because `case_sensitive: false` at a call site reads
/// as the opposite of what it means about as often as not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Case {
    /// `Alden` matches `alden`. The default.
    #[default]
    Ignore,
    /// `Alden` matches only `Alden`.
    Respect,
}

/// One rewrite the user asked for.
///
/// Built by [`Rule::new`] for the common case, or [`Rule::builder`] when the
/// matching or the case needs to change. There is no literal form.
///
/// # Why `Deserialize` is allowed to build one
///
/// Tenet 1 says a struct is built by a constructor, and a derived
/// `Deserialize` is a second way in. It is allowed here because there is no
/// invariant for it to skip: a rule's *validity* is decided by
/// [`Substituter::compile`], which is the only thing that can say whether a
/// pattern is usable, and it says so out loud. Contrast [`crate::units`],
/// where the constructor **is** the check and a derive would be a hole.
#[derive(Debug, Clone, PartialEq, Eq, bon::Builder, Serialize, Deserialize)]
#[builder(on(String, into))]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Rule {
    /// What to look for. Its meaning depends on [`Rule::matching`].
    pattern: String,
    /// What to put there instead. For [`Match::Regex`], `$1` is a capture.
    replacement: String,
    /// How `pattern` is interpreted.
    #[builder(default)]
    #[serde(default)]
    matching: Match,
    /// Whether capitalisation has to agree.
    #[builder(default)]
    #[serde(default)]
    case: Case,
    /// Off keeps the rule in the list without running it — how somebody turns
    /// a rule off to test something without losing what they typed.
    #[builder(default = true)]
    #[serde(default = "yes")]
    enabled: bool,
}

/// A rule with no `enabled` line is on. Off has to be asked for.
const fn yes() -> bool {
    true
}

impl Rule {
    /// The rule almost everybody writes: literal text, whole words, any case.
    #[must_use]
    pub fn new<P: Into<String>, R: Into<String>>(pattern: P, replacement: R) -> Self {
        Self {
            pattern: pattern.into(),
            replacement: replacement.into(),
            matching: Match::Words,
            case: Case::Ignore,
            enabled: true,
        }
    }

    /// What to look for.
    #[must_use]
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// What to put there instead.
    #[must_use]
    pub fn replacement(&self) -> &str {
        &self.replacement
    }

    /// How the pattern is interpreted.
    #[must_use]
    pub const fn matching(&self) -> Match {
        self.matching
    }

    /// Whether capitalisation has to agree.
    #[must_use]
    pub const fn case(&self) -> Case {
        self.case
    }

    /// Whether the rule runs at all.
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// The regular expression source this rule compiles to.
    ///
    /// Escaped for the two literal kinds, used as written for [`Match::Regex`].
    /// Whole-word matching only wraps an edge that is alphanumeric: `\b` next
    /// to punctuation matches in the opposite place from where anyone expects,
    /// so a rule for `:)` would never fire.
    fn source(&self) -> String {
        match self.matching {
            Match::Regex => self.pattern.clone(),
            Match::Anywhere => regex::escape(&self.pattern),
            Match::Words => {
                let escaped = regex::escape(&self.pattern);
                let alnum = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
                let left = if alnum(self.pattern.chars().next()) {
                    r"\b"
                } else {
                    ""
                };
                let right = if alnum(self.pattern.chars().next_back()) {
                    r"\b"
                } else {
                    ""
                };
                format!("{left}{escaped}{right}")
            }
        }
    }

    /// The replacement as the `regex` crate will read it.
    ///
    /// `$1` is a capture reference there, which is what somebody writing a
    /// regular expression rule meant. In a literal rule it is a dollar sign
    /// followed by a one, so it is escaped — otherwise typing a price would
    /// quietly expand to nothing.
    fn expansion(&self) -> String {
        match self.matching {
            Match::Regex => self.replacement.clone(),
            Match::Words | Match::Anywhere => self.replacement.replace('$', "$$"),
        }
    }
}

/// A compiled rule list, ready to run on every utterance.
///
/// Built by [`Substituter::compile`], which returns the rules it could not use
/// alongside it. That pairing is the point: in 0.7 a rule that would not
/// compile vanished into the log, so the count beside the list read "6 rules
/// active" over seven rules, and the missing one was always the one somebody
/// had just typed.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct Substituter {
    compiled: Vec<(Regex, String)>,
}

impl Substituter {
    /// Compile the enabled rules, and say which ones could not be used.
    ///
    /// Never fails: one unusable rule must not stop the other four hundred
    /// working. Every rule that is dropped comes back as [`Advice`] naming the
    /// pattern, so the list in the interface can mark it rather than showing it
    /// as active while it silently does nothing.
    #[must_use]
    pub fn compile(rules: &[Rule]) -> (Self, Vec<Advice>) {
        let mut compiled = Vec::new();
        let mut advice = Vec::new();

        if let Some(ignored) = rules.len().checked_sub(MAX_RULES).filter(|n| *n > 0) {
            advice.push(Advice::serious(
                format!(
                    "Only the first {MAX_RULES} substitution rules are used, so {ignored} of \
                     yours are being ignored."
                ),
                Where::Words,
            ));
        }

        for rule in rules.iter().take(MAX_RULES) {
            if !rule.enabled() {
                continue;
            }
            match compile_one(rule) {
                Ok(pair) => compiled.push(pair),
                Err(why) => advice.push(Advice::serious(
                    format!("The rule for {:?} will not run: {why}", rule.pattern()),
                    Where::Words,
                )),
            }
        }

        (Self { compiled }, advice)
    }

    /// How many rules will actually run.
    #[must_use]
    pub const fn active(&self) -> usize {
        self.compiled.len()
    }

    /// Rewrite one piece of text.
    ///
    /// Safe with no rules loaded, in which case the text comes back untouched.
    ///
    /// # One pass, in order
    ///
    /// Each rule is applied once, to the output of the rule before it. A rule
    /// can therefore still feed a *later* one — `brb → afk` followed by
    /// `afk → away from keyboard` expands both — which is the chaining anybody
    /// actually wants.
    ///
    /// What it deliberately does **not** do is run to a fixed point. 0.7 looped
    /// up to three times "because rules can feed each other", and that model is
    /// wrong for text rewriting in a way its own tests never showed: a rule
    /// whose replacement still matches its own pattern fires again on every
    /// pass. `(\d+) degrees → $1 degrees celsius` produced
    /// `20 degrees celsius celsius celsius`, and a pair of rules pointing at
    /// each other cost three passes on every utterance forever.
    ///
    /// One pass is terminating, order-dependent in a way somebody can reason
    /// about, and fires each rule exactly once. A rule that needs an earlier
    /// rule's output is fixed by moving it down the list.
    #[must_use]
    pub fn apply(&self, text: &str) -> String {
        let mut result = text.to_owned();
        for (pattern, expansion) in &self.compiled {
            result = pattern
                .replace_all(&result, expansion.as_str())
                .into_owned();
        }
        result
    }
}

/// Why a rule cannot be used.
///
/// A fault rather than advice: this one *failed*, at a specific rule, with a
/// cause. [`Substituter::compile`] turns it into advice at the boundary,
/// because by then the question has changed from "did this compile" to "what
/// should the user be shown".
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BadRule {
    /// A rule with nothing to look for would match at every position.
    #[error("the pattern is empty")]
    NoPattern,
    /// The regular expression does not compile.
    #[error("{0}")]
    NotARegex(String),
    /// The replacement refers to a capture group the pattern does not have.
    ///
    /// The `regex` crate expands an unknown group to nothing rather than
    /// failing, so without this check a typo in `$1` deletes text silently on
    /// every utterance from then on.
    #[error("the replacement uses ${0}, but the pattern has no such group")]
    NoSuchGroup(String),
}

/// Compile one rule, or say why it cannot be.
fn compile_one(rule: &Rule) -> Result<(Regex, String), BadRule> {
    if rule.pattern().is_empty() {
        return Err(BadRule::NoPattern);
    }
    let mut builder = regex::RegexBuilder::new(&rule.source());
    builder.case_insensitive(matches!(rule.case(), Case::Ignore));
    let pattern = builder
        .build()
        .map_err(|error| BadRule::NotARegex(error.to_string()))?;

    let expansion = rule.expansion();
    if let Some(missing) = unknown_group(&pattern, &expansion) {
        return Err(BadRule::NoSuchGroup(missing));
    }
    Ok((pattern, expansion))
}

/// The first capture reference in `expansion` that `pattern` cannot satisfy.
///
/// The `regex` crate is deliberately forgiving here — an unknown group expands
/// to the empty string — which is exactly the failure mode this codebase does
/// not accept. A rule that quietly deletes text is worse than one that refuses
/// to load, because only the second one can be seen.
fn unknown_group(pattern: &Regex, expansion: &str) -> Option<String> {
    let named: Vec<&str> = pattern.capture_names().flatten().collect();
    let groups = pattern.captures_len();

    let mut rest = expansion;
    while let Some(at) = rest.find('$') {
        rest = rest.get(at.saturating_add(1)..)?;
        // `$$` is how the crate spells a literal dollar sign; skip both.
        if rest.starts_with('$') {
            rest = rest.get(1..)?;
            continue;
        }
        let (reference, tail) = if rest.starts_with('{') {
            let close = rest.find('}')?;
            (rest.get(1..close)?, rest.get(close.saturating_add(1)..)?)
        } else {
            let end = rest
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            (rest.get(..end)?, rest.get(end..)?)
        };
        rest = tail;

        if reference.is_empty() {
            continue; // a bare `$` at the end is literal text to the crate too
        }
        let known = reference
            .parse::<usize>()
            .map_or_else(|_| named.contains(&reference), |index| index < groups);
        if !known {
            return Some(reference.to_owned());
        }
    }
    None
}

/// The rules offered on first run.
///
/// The expansions almost everyone wants, plus nothing clever. A starter list
/// that guesses at names or jargon is a list somebody has to notice and delete.
#[must_use]
pub fn starter_rules() -> Vec<Rule> {
    [
        ("brb", "be right back"),
        ("afk", "away from keyboard"),
        ("gg", "good game"),
        ("idk", "I don't know"),
        ("imo", "in my opinion"),
        ("btw", "by the way"),
        ("tbh", "to be honest"),
        ("nvm", "never mind"),
    ]
    .into_iter()
    .map(|(pattern, replacement)| Rule::new(pattern, replacement))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picker that offers two of three ways to match is a picker that hides
    /// one. There is no way to count an enum's variants at runtime, so this
    /// counts what `ALL` holds and leaves the number where a reviewer adding a
    /// variant will walk into it.
    #[test]
    fn every_way_of_matching_is_offered() {
        assert_eq!(Match::ALL.len(), 3, "a variant was added and ALL was not");
        for one in Match::ALL {
            assert_eq!(
                Match::ALL.iter().filter(|other| *other == one).count(),
                1,
                "{one:?} appears twice"
            );
        }
    }

    fn rewrite(rules: &[Rule], text: &str) -> String {
        let (substituter, advice) = Substituter::compile(rules);
        assert!(advice.is_empty(), "{advice:?}");
        substituter.apply(text)
    }

    #[test]
    fn a_plain_rule_replaces_a_whole_word() {
        let rules = [Rule::new("brb", "be right back")];
        assert_eq!(rewrite(&rules, "brb, kettle"), "be right back, kettle");
    }

    /// The reason whole-word is the default. A substring rule for "al" mauls
    /// "also", "always" and "metal", and somebody types one on their first day.
    #[test]
    fn a_whole_word_rule_leaves_longer_words_alone() {
        let rules = [Rule::new("al", "AL")];
        assert_eq!(
            rewrite(&rules, "also always metal al"),
            "also always metal AL"
        );
    }

    #[test]
    fn matching_anywhere_is_available_when_it_is_wanted() {
        let rules = [Rule::builder()
            .pattern("al")
            .replacement("AL")
            .matching(Match::Anywhere)
            .build()];
        assert_eq!(rewrite(&rules, "metal"), "metAL");
    }

    #[test]
    fn case_is_ignored_unless_it_is_asked_for() {
        let loose = [Rule::new("alden", "Alden")];
        assert_eq!(rewrite(&loose, "ALDEN"), "Alden");

        let strict = [Rule::builder()
            .pattern("alden")
            .replacement("Alden")
            .case(Case::Respect)
            .build()];
        assert_eq!(rewrite(&strict, "ALDEN"), "ALDEN");
    }

    /// `\b` next to punctuation matches in the opposite place from where
    /// anybody expects, so a rule for a smiley would never have fired.
    #[test]
    fn a_pattern_of_punctuation_still_matches() {
        let rules = [Rule::new(":)", "smiley face")];
        assert_eq!(rewrite(&rules, "nice :)"), "nice smiley face");
    }

    #[test]
    fn a_regex_rule_can_use_its_captures() {
        let rules = [Rule::builder()
            .pattern(r"(\d+) degrees")
            .replacement("$1 degrees celsius")
            .matching(Match::Regex)
            .build()];
        assert_eq!(
            rewrite(&rules, "it is 20 degrees"),
            "it is 20 degrees celsius"
        );
    }

    /// A dollar sign is a dollar sign in a rule somebody typed as plain text.
    /// Left unescaped it is a capture reference, and "$5" expands to nothing.
    #[test]
    fn a_literal_rule_does_not_read_dollars_as_captures() {
        let rules = [Rule::new("fiver", "$5")];
        assert_eq!(rewrite(&rules, "a fiver"), "a $5");
    }

    /// A rule feeding a LATER rule is a feature: expansions compose down the
    /// list, which is the chaining anybody actually writes.
    #[test]
    fn a_rule_can_feed_a_later_one() {
        let rules = [
            Rule::new("brb", "afk"),
            Rule::new("afk", "away from keyboard"),
        ];
        assert_eq!(rewrite(&rules, "brb"), "away from keyboard");
    }

    /// And feeding an EARLIER one does not, on purpose. The alternative is
    /// running to a fixed point, which is what 0.7 did and is the reason the
    /// two tests below exist.
    #[test]
    fn a_rule_does_not_feed_an_earlier_one() {
        let rules = [
            Rule::new("afk", "away from keyboard"),
            Rule::new("brb", "afk"),
        ];
        assert_eq!(
            rewrite(&rules, "brb"),
            "afk",
            "move the rule down the list; do not make the engine guess"
        );
    }

    /// The bug a fixed point hides. This rule's own output still matches its
    /// own pattern, so 0.7's three passes turned one utterance into
    /// "20 degrees celsius celsius celsius".
    #[test]
    fn a_rule_whose_output_still_matches_it_runs_once() {
        let rules = [Rule::builder()
            .pattern(r"(\d+) degrees")
            .replacement("$1 degrees celsius")
            .matching(Match::Regex)
            .build()];
        assert_eq!(
            rewrite(&rules, "it is 20 degrees"),
            "it is 20 degrees celsius"
        );
    }

    /// Two rules pointing at each other terminate rather than looping. 0.7 paid
    /// three passes for this on every utterance, forever, in silence.
    #[test]
    fn two_rules_pointing_at_each_other_terminate() {
        let rules = [Rule::new("ping", "pong"), Rule::new("pong", "ping")];
        assert_eq!(rewrite(&rules, "ping"), "ping", "one pass each, then done");
    }

    #[test]
    fn a_disabled_rule_is_kept_but_not_run() {
        let rules = [Rule::builder()
            .pattern("brb")
            .replacement("be right back")
            .enabled(false)
            .build()];
        let (substituter, advice) = Substituter::compile(&rules);
        assert_eq!(substituter.active(), 0);
        assert!(advice.is_empty(), "turning a rule off is not a fault");
        assert_eq!(substituter.apply("brb"), "brb");
    }

    /// The 0.7 bug. A rule that will not compile vanished into the log, and the
    /// count beside the list said six over seven rules.
    #[test]
    fn a_rule_that_will_not_compile_is_reported_not_dropped() {
        let rules = [
            Rule::new("brb", "be right back"),
            Rule::builder()
                .pattern("(unclosed")
                .replacement("nothing")
                .matching(Match::Regex)
                .build(),
        ];
        let (substituter, advice) = Substituter::compile(&rules);
        assert_eq!(substituter.active(), 1, "the good one still runs");
        assert_eq!(advice.len(), 1, "{advice:?}");
        assert!(
            advice[0].text().contains("unclosed"),
            "{}",
            advice[0].text()
        );
        assert_eq!(advice[0].at(), Where::Words);
    }

    #[test]
    fn an_empty_pattern_is_refused() {
        let rules = [Rule::new("", "something")];
        let (substituter, advice) = Substituter::compile(&rules);
        assert_eq!(substituter.active(), 0);
        assert_eq!(advice.len(), 1, "{advice:?}");
    }

    /// The `regex` crate expands an unknown group to nothing rather than
    /// failing, so without this check a typo silently deletes text on every
    /// utterance from then on.
    #[test]
    fn a_capture_that_does_not_exist_is_refused_rather_than_deleting_text() {
        let rules = [Rule::builder()
            .pattern(r"(\d+) degrees")
            .replacement("$2 degrees")
            .matching(Match::Regex)
            .build()];
        let (substituter, advice) = Substituter::compile(&rules);
        assert_eq!(substituter.active(), 0, "it would have deleted the number");
        assert_eq!(advice.len(), 1, "{advice:?}");
        assert!(advice[0].text().contains('2'), "{}", advice[0].text());
    }

    #[test]
    fn a_named_capture_that_does_exist_is_accepted() {
        let rules = [Rule::builder()
            .pattern(r"(?<count>\d+) degrees")
            .replacement("${count} degrees celsius")
            .matching(Match::Regex)
            .build()];
        assert_eq!(rewrite(&rules, "20 degrees"), "20 degrees celsius");
    }

    /// A list long enough to cost time on every utterance is truncated, and
    /// saying so is the whole difference between a limit and a silent one.
    #[test]
    fn a_pathological_list_is_truncated_out_loud() {
        let rules: Vec<Rule> = (0..MAX_RULES.saturating_add(5))
            .map(|n| Rule::new(format!("word{n}"), "x"))
            .collect();
        let (substituter, advice) = Substituter::compile(&rules);
        assert_eq!(substituter.active(), MAX_RULES);
        assert!(
            advice.iter().any(|a| a.text().contains('5')),
            "how many were dropped has to be in the sentence: {advice:?}"
        );
    }

    #[test]
    fn no_rules_leaves_the_text_alone() {
        let (substituter, advice) = Substituter::compile(&[]);
        assert!(advice.is_empty());
        assert_eq!(
            substituter.apply("nothing happens here"),
            "nothing happens here"
        );
    }

    /// The starter list has to survive its own compiler. It is the first thing
    /// a new user runs, and a broken one would be reported as their mistake.
    #[test]
    fn the_starter_rules_all_compile() {
        let rules = starter_rules();
        let (substituter, advice) = Substituter::compile(&rules);
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(substituter.active(), rules.len());
        assert_eq!(substituter.apply("brb, gg"), "be right back, good game");
    }
}
