//! What the app is actually going to do, worked out in one place.
//!
//! There are three ways to run — speak what was said, speak a translation made
//! by downloaded models, or speak a translation made by the recogniser itself —
//! and three questions that decide whether any of them works:
//!
//! | | |
//! |---|---|
//! | what language will be **heard** | the recogniser has to understand it |
//! | what language will be **spoken** | the voice has to pronounce it |
//! | can this build say it at all | the voice has to load |
//!
//! In 0.7 every one of those was answered separately, in whichever module
//! happened to need it, and the answers disagreed. The settings window warned
//! that a Japanese voice "is not an English voice" while translating English
//! *into* Japanese, because that check compared the voice against the
//! recognition model and knew nothing about translation. The pipeline decided
//! the same question a third way and the bug report a fourth.
//!
//! So one function works out the whole picture and everything else reads it.
//! **Nothing else is allowed to reason about languages on its own.**
//!
//! # Why this takes so many arguments
//!
//! `core` cannot see the disk, so it cannot ask which voices are installed or
//! whether a translation pair was downloaded. Those answers arrive as
//! arguments: [`Recogniser`], a slice of [`Voice`], and an optional [`Route`].
//!
//! That is the layering rule paying for itself. 0.7's `plan.py` imported the
//! translation catalogue to work out a route, which meant the tests for "which
//! voice is right for this output" quietly needed a model on disk — four of
//! them passed on the author's machine and failed in CI for exactly that
//! reason. Every test in this module runs on a machine that has downloaded
//! nothing.

use std::fmt;

use crate::advice::{Advice, Where};
use crate::language::{Heard, Language, Spoken};
use crate::modes::{RecognitionMode, TriggerMode, WhisperTask};
use crate::settings::{Settings, Translation};

/// How big the recognition model is, which decides what it can be asked to do.
///
/// Not a number, because the useful question is never "how many parameters" —
/// it is "is this one good enough to translate", and the answer was measured
/// rather than reasoned about. See [`Grade::translates_well`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grade {
    /// Fastest, and the worst at everything else.
    Tiny,
    /// The default in 0.7. Fine for transcribing English.
    Base,
    /// The first size that translates usefully.
    Small,
    /// Better again, at about three times the cost of small.
    Medium,
    /// The best available, and the slowest.
    Large,
    /// A model whose name this build does not recognise.
    ///
    /// A converted model in a directory somebody chose. We say nothing about
    /// it rather than guessing — a wrong warning about a working setup is
    /// worse than no warning, because it teaches people to ignore the panel.
    Unknown,
}

impl Grade {
    /// Whether asking this model to translate produces something trustworthy.
    ///
    /// Measured on synthesised German in 0.7: `base` returned "can you be nice
    /// to me?" for "kannst du mich hören?" — a fluent sentence that does not
    /// mean what was said, which is the worst possible failure for this app.
    /// `small` gets it right, at about 1.1 s per utterance against base's
    /// 0.36 s on the same CPU.
    #[must_use]
    pub const fn translates_well(self) -> bool {
        match self {
            Self::Tiny | Self::Base => false,
            Self::Small | Self::Medium | Self::Large | Self::Unknown => true,
        }
    }

    /// The grade named by a model directory, ignoring any `.en` suffix.
    fn of(name: &str) -> Self {
        let stem = name.trim().to_lowercase();
        let stem = stem.strip_suffix(".en").unwrap_or(&stem);
        // `large-v3`, `distil-large-v3` and plain `large` are all Large.
        if stem.contains("large") {
            Self::Large
        } else if stem.contains("medium") {
            Self::Medium
        } else if stem.contains("small") {
            Self::Small
        } else if stem.contains("base") {
            Self::Base
        } else if stem.contains("tiny") {
            Self::Tiny
        } else {
            Self::Unknown
        }
    }
}

/// Which languages a recognition model can hear.
///
/// The `.en` models are a genuinely different thing, not a tuned variant: fed
/// German they do not fail, they transcribe it *as English* and return fluent
/// nonsense. That is why this is in the type rather than a note somewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Understands {
    /// English, and nothing else, whatever it is fed.
    EnglishOnly,
    /// Any of the languages Whisper was trained on.
    AnyLanguage,
}

/// The recognition model, as far as the plan needs to know.
///
/// A description, not the model. `core` never loads one — this is what the
/// caller found on disk, reduced to the two properties that change what the
/// app will do.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Recogniser {
    name: String,
    grade: Grade,
    understands: Understands,
}

impl Recogniser {
    /// Describe the model in a directory of this name.
    ///
    /// Never fails. An unrecognised name gives [`Grade::Unknown`] and
    /// [`Understands::AnyLanguage`], which are the assumptions that produce no
    /// warnings — silence about a model we cannot judge, rather than a guess.
    #[must_use]
    pub fn from_name<N: Into<String>>(name: N) -> Self {
        let name = name.into();
        let understands = if name.trim().to_lowercase().ends_with(".en") {
            Understands::EnglishOnly
        } else {
            Understands::AnyLanguage
        };
        let grade = Grade::of(&name);
        Self {
            name,
            grade,
            understands,
        }
    }

    /// The directory name, as it appears in a report.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How big it is.
    #[must_use]
    pub const fn grade(&self) -> Grade {
        self.grade
    }

    /// Which languages it can hear.
    #[must_use]
    pub const fn understands(&self) -> Understands {
        self.understands
    }
}

/// Whether this build can actually make a voice speak.
///
/// **Proven, not present.** 0.7 answered this by checking that a directory
/// existed, so a phonemizer that was installed but would not load passed the
/// check and then failed inside synthesis, once per utterance, as "Failed to
/// process utterance". The caller of this module is expected to have *loaded*
/// the voice before saying [`Speakable::Yes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Speakable {
    /// It loaded.
    Yes,
    /// It did not, and this is what went wrong.
    No(String),
}

/// A voice, as far as the plan needs to know.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Voice {
    key: String,
    speaks: Option<Language>,
    speakable: Speakable,
}

impl Voice {
    /// Describe an installed voice.
    ///
    /// `speaks` is `None` for a voice with no declared language — one built in
    /// the Studio, for instance. The plan then says nothing about its language
    /// rather than guessing, because guessing produced a wrong warning on every
    /// custom voice in 0.7.
    #[must_use]
    pub fn new<K: Into<String>>(
        key: K,
        speaks: Option<Language>,
        speakable: Speakable,
    ) -> Self {
        Self {
            key: key.into(),
            speaks,
            speakable,
        }
    }

    /// The key, as it appears in the voices directory and in the settings file.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The language it was trained on, if it declares one.
    #[must_use]
    pub const fn speaks(&self) -> Option<Language> {
        self.speaks
    }

    /// Whether it loads.
    #[must_use]
    pub const fn speakable(&self) -> &Speakable {
        &self.speakable
    }

    /// Whether it loads, as a plain question.
    #[must_use]
    pub const fn is_speakable(&self) -> bool {
        matches!(self.speakable, Speakable::Yes)
    }
}

/// One translation model: a pair of languages, in one direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Hop {
    source: Language,
    target: Language,
}

impl Hop {
    /// A model that translates one language into another.
    #[must_use]
    pub const fn new(source: Language, target: Language) -> Self {
        Self { source, target }
    }

    /// What goes in.
    #[must_use]
    pub const fn source(self) -> Language {
        self.source
    }

    /// What comes out.
    #[must_use]
    pub const fn target(self) -> Language {
        self.target
    }
}

impl fmt::Display for Hop {
    /// `en_de`, which is also the directory name the pair lives in.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}_{}", self.source.code(), self.target.code())
    }
}

/// A chain of one or more hops that actually joins up.
///
/// The invariant is the point: each hop starts where the last one finished.
/// A "route" that did not was expressible in 0.7 as a list of pairs, and the
/// only thing checking it was the loop that used it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Route {
    hops: Vec<Hop>,
}

/// Why a proposed chain is not a route.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BrokenRoute {
    /// A route with no hops translates nothing, which is `None`, not a route.
    #[error("a route needs at least one hop")]
    Empty,
    /// Two consecutive hops that do not join up.
    #[error("{from} does not continue into {into}")]
    Disjoint {
        /// The hop that finishes.
        from: Hop,
        /// The hop that was supposed to carry on from it.
        into: Hop,
    },
}

impl Route {
    /// The one-model case: a pair that translates directly.
    #[must_use]
    pub fn direct(source: Language, target: Language) -> Self {
        Self {
            hops: vec![Hop::new(source, target)],
        }
    }

    /// A chain, checked.
    ///
    /// # Errors
    ///
    /// [`BrokenRoute`] when the chain is empty or does not join up.
    pub fn new(hops: Vec<Hop>) -> Result<Self, BrokenRoute> {
        let Some(first) = hops.first() else {
            return Err(BrokenRoute::Empty);
        };
        let mut carrying = *first;
        for hop in hops.iter().skip(1) {
            if carrying.target() != hop.source() {
                return Err(BrokenRoute::Disjoint {
                    from: carrying,
                    into: *hop,
                });
            }
            carrying = *hop;
        }
        Ok(Self { hops })
    }

    /// What goes in at the start.
    #[must_use]
    pub fn source(&self) -> Language {
        self.hops
            .first()
            .map_or(Language::English, |hop| hop.source())
    }

    /// What comes out at the end.
    #[must_use]
    pub fn target(&self) -> Language {
        self.hops
            .last()
            .map_or(Language::English, |hop| hop.target())
    }

    /// The hops, in order.
    #[must_use]
    pub fn hops(&self) -> &[Hop] {
        &self.hops
    }

    /// Whether one model does the whole job.
    #[must_use]
    pub const fn is_direct(&self) -> bool {
        self.hops.len() == 1
    }
}

impl fmt::Display for Route {
    /// `English -> German -> Japanese`, in the terms a user thinks in.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.source())?;
        for hop in &self.hops {
            write!(f, " -> {}", hop.target())?;
        }
        Ok(())
    }
}

/// Work out how to get from one language to another with what is installed.
///
/// `installed` is every pair that is present — which `core` cannot look up, so
/// it arrives as an argument. That is the layering rule again: 0.7's `route`
/// imported the translation catalogue, which is why the tests that used it
/// needed models on disk.
///
/// A direct model always wins. Pivoting costs a second forward pass and
/// compounds the first one's errors, so it is a fallback rather than a design.
///
/// Returns `None` when it cannot be done at all — which is a real answer the
/// plan turns into "your own words will be spoken untranslated", rather than a
/// silence somebody has to notice for themselves.
#[must_use]
pub fn route(
    installed: &[Hop],
    source: Language,
    target: Language,
    pivot: Language,
) -> Option<Route> {
    if source == target {
        return None;
    }
    let has = |from: Language, to: Language| {
        installed
            .iter()
            .any(|hop| hop.source() == from && hop.target() == to)
    };

    if has(source, target) {
        return Some(Route::direct(source, target));
    }
    // A pivot through one of the two ends is not a pivot, it is the direct
    // model that was already checked for and is not there.
    if pivot == source || pivot == target {
        return None;
    }
    if has(source, pivot) && has(pivot, target) {
        return Route::new(vec![Hop::new(source, pivot), Hop::new(pivot, target)]).ok();
    }
    None
}

/// Where the models run, for the plan to say out loud.
///
/// An input, not a discovery: `core` cannot open a CUDA library, so whoever
/// builds the plan answers this and the plan carries it. It is here because
/// the bug report that brought it here read "stream has stopped: this machine
/// cannot re-read the buffer" — about a machine with an RTX 5080, running a
/// build with no CUDA in it, which nothing on the screen or in the report
/// said. A plan that names the device is a report that answers itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunsOn {
    /// The graphics card, through CUDA.
    GraphicsCard,
    /// The processor, and why.
    Processor(WhyProcessor),
}

/// Why the processor, when it is the processor.
///
/// Three different sentences, because three different things follow from
/// them: change a setting, get a different build, or fetch the libraries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhyProcessor {
    /// The settings say so.
    Chosen,
    /// This build has no CUDA code in it at all.
    NotBuiltIn,
    /// The build has CUDA and its runtime libraries would not open.
    LibrariesMissing,
}

impl fmt::Display for RunsOn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::GraphicsCard => f.write_str("graphics card"),
            Self::Processor(WhyProcessor::Chosen) => {
                f.write_str("processor (chosen in the settings)")
            }
            Self::Processor(WhyProcessor::NotBuiltIn) => {
                f.write_str("processor (this build was compiled without CUDA)")
            }
            Self::Processor(WhyProcessor::LibrariesMissing) => {
                f.write_str("processor (the CUDA libraries could not be opened)")
            }
        }
    }
}

/// The whole picture: what goes in, what comes out, and everything wrong.
///
/// The settings window, the line written to the log at startup and the bug
/// report all render *this value*, which is why they can no longer contradict
/// one another. Private fields and no public constructor: the only way to have
/// one is [`build`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Plan {
    translation: Translation,
    trigger: TriggerMode,
    recognition: RecognitionMode,
    heard: Heard,
    spoken: Spoken,
    /// The target that was *asked* for, which is not always the one that comes
    /// out: with no model for the pair, `spoken` falls back to `heard`, and a
    /// summary built from that alone reads "English to English" while the user
    /// is looking at a form that says German.
    requested: Option<Language>,
    voice: Option<String>,
    route: Option<Route>,
    /// Where the recogniser and the translation chain run. See [`RunsOn`].
    runs_on: RunsOn,
    advice: Vec<Advice>,
}

impl Plan {
    /// Where the models run.
    #[must_use]
    pub const fn runs_on(&self) -> RunsOn {
        self.runs_on
    }

    /// How speech is translated, if at all.
    #[must_use]
    pub const fn translation(&self) -> Translation {
        self.translation
    }

    /// How speech is started.
    #[must_use]
    pub const fn trigger(&self) -> TriggerMode {
        self.trigger
    }

    /// When recognition happens.
    #[must_use]
    pub const fn recognition(&self) -> RecognitionMode {
        self.recognition
    }

    /// The language the recogniser has to understand.
    #[must_use]
    pub const fn heard(&self) -> Heard {
        self.heard
    }

    /// The language the text reaching the voice will actually be in.
    ///
    /// Not the translation target. With translation on and no model for the
    /// pair, the words stay in the source language while the target says
    /// otherwise — following the target there is what produced English read in
    /// a German accent.
    #[must_use]
    pub const fn spoken(&self) -> Spoken {
        self.spoken
    }

    /// The voice that will speak, if one was chosen and installed.
    #[must_use]
    pub fn voice(&self) -> Option<&str> {
        self.voice.as_deref()
    }

    /// The chain that will be loaded, if any.
    #[must_use]
    pub const fn route(&self) -> Option<&Route> {
        self.route.as_ref()
    }

    /// What the recogniser is asked for.
    ///
    /// Derived, never stored. In 0.7 it lived in the settings file next to
    /// `translation.enabled`, where the two could disagree and did: a config
    /// with both set had Whisper translate to English and then a model chain
    /// translate that again, while every report said the output was English.
    #[must_use]
    pub const fn task(&self) -> WhisperTask {
        self.translation.task()
    }

    /// Everything wrong with this plan, worst first.
    pub fn advice(&self) -> &[Advice] {
        &self.advice
    }

    /// Whether anything at all is wrong.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.advice.is_empty()
    }

    /// Whether the far end will hear something *wrong*, as opposed to merely
    /// worse than it could be.
    #[must_use]
    pub fn is_serious(&self) -> bool {
        self.advice.iter().any(Advice::is_serious)
    }

    /// One line describing the plan, in the terms a user thinks in.
    #[must_use]
    pub fn summary(&self) -> String {
        match self.translation {
            Translation::Off => {
                format!("Speaking {} as recognised", self.spoken.language())
            }
            Translation::Recogniser { source } => {
                format!("Translating {source} to English by the recogniser")
            }
            Translation::Models { source, target } => self.route.as_ref().map_or_else(
                || {
                    format!(
                        "No model for {source} to {target}; speaking {} as recognised",
                        self.spoken.language()
                    )
                },
                |route| format!("Translating {route}"),
            ),
        }
    }

    /// What the app will do, as name-and-value pairs.
    ///
    /// Pairs rather than formatted lines, because a window lays them out in
    /// two columns and a terminal pads them with spaces, and neither should
    /// have to unpick the other's formatting to do it. [`Plan::describe`] is
    /// the terminal's version, built from this.
    ///
    /// Deliberately **without** the advice: what the app is going to do and
    /// what is wrong with it are two different lists, and joining them is how
    /// 0.7's window came to show the same problem twice in two shapes.
    #[must_use]
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        let mut facts = vec![
            ("triggering", self.trigger.to_string()),
            (
                "recognition",
                format!("{} ({})", self.recognition, self.task()),
            ),
            ("runs on", self.runs_on.to_string()),
            ("heard", self.heard.language().to_string()),
            ("spoken", self.spoken.language().to_string()),
            ("voice", self.voice().unwrap_or("(none chosen)").to_owned()),
            ("summary", self.summary()),
        ];
        if let Some(requested) = self.requested {
            facts.push(("requested", requested.to_string()));
        }
        if let Some(route) = self.route.as_ref() {
            let chain: Vec<String> = route.hops().iter().map(Hop::to_string).collect();
            facts.push(("chain", chain.join(" via ")));
        }
        facts
    }

    /// The plan as lines for a log or a bug report.
    ///
    /// The same value the settings window renders — see [`Plan::facts`], which
    /// this is built from. 0.7's diagnostics re-derived all of this and got it
    /// wrong in exactly the way the settings window used to: it reported a
    /// voice/model language mismatch without ever mentioning that translation
    /// was on.
    #[must_use]
    pub fn describe(&self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .facts()
            .into_iter()
            .map(|(name, value)| format!("{name:<12}: {value}"))
            .collect();
        for one in &self.advice {
            let tag = if one.is_serious() { "PROBLEM" } else { "note" };
            lines.push(format!("{tag:<12}: {one}"));
        }
        lines
    }
}

/// Work out what will happen, and everything wrong with it.
///
/// Every argument after `settings` is an answer `core` cannot look up for
/// itself: what model is installed, which voices are, and whether a translation
/// chain exists for the pair. `route` is `None` when nothing can translate the
/// pair — which is a case with a wrong answer, not a missing one, and is
/// handled here rather than left to whoever asked.
///
/// Never fails. A plan with problems is still a plan; refusing to produce one
/// would leave the settings window with nothing to render at the exact moment
/// it most needs to explain itself.
#[must_use]
pub fn build(
    settings: &Settings,
    recogniser: &Recogniser,
    library: &[Voice],
    route: Option<Route>,
    runs_on: RunsOn,
) -> Plan {
    with_voice(settings, recogniser, library, route, runs_on, None)
}

/// Work out what would happen if a *different* voice were chosen.
///
/// `instead` overrides the settings' voice without writing it there, which is
/// what lets the settings window answer "what would happen if I picked this?"
/// before anybody commits to it — and what makes `--voice` on the command line
/// mean the same thing to the plan as it does to the synthesiser.
///
/// Without this the two disagree, quietly and in the worst direction: 0.7's
/// interface previewed a voice it was not going to use.
#[must_use]
pub fn with_voice(
    settings: &Settings,
    recogniser: &Recogniser,
    library: &[Voice],
    route: Option<Route>,
    runs_on: RunsOn,
    instead: Option<&str>,
) -> Plan {
    let mut advice = Vec::new();
    let heard = settings.heard();

    // -- can the recogniser hear it ------------------------------------------
    if matches!(recogniser.understands(), Understands::EnglishOnly)
        && heard.language() != Language::English
    {
        advice.push(Advice::serious(
            format!(
                "{} only understands English, but you are speaking {}. Speech will be \
                 transcribed as English and the result will be wrong.",
                recogniser.name(),
                heard.language()
            ),
            Where::Recognition,
        ));
    }

    // -- what will actually reach the voice ----------------------------------
    let (spoken, route, requested) =
        settle_output(settings, recogniser, route, &mut advice);

    // -- can the voice say it ------------------------------------------------
    let voice = settle_voice(
        instead.or_else(|| settings.voice()),
        library,
        spoken,
        &mut advice,
    );

    advice.sort_by_key(|one| core::cmp::Reverse(one.severity()));

    Plan {
        translation: settings.translation(),
        trigger: settings.trigger(),
        recognition: settings.recognition(),
        heard,
        spoken,
        requested,
        voice,
        route,
        runs_on,
        advice,
    }
}

/// Decide what language the text reaching the voice will be in.
///
/// This is the function the "English read in a German accent" bug lived in.
/// The rule it now follows in one sentence: **the language of the output is the
/// language of the words, not the language that was asked for.**
fn settle_output(
    settings: &Settings,
    recogniser: &Recogniser,
    route: Option<Route>,
    advice: &mut Vec<Advice>,
) -> (Spoken, Option<Route>, Option<Language>) {
    let heard = settings.heard().language();
    match settings.translation() {
        Translation::Off => (Spoken::new(heard), None, None),

        Translation::Recogniser { .. } => {
            if !recogniser.grade().translates_well() {
                advice.push(Advice::note(
                    format!(
                        "{} is too small to translate well — it produces fluent sentences that \
                         do not mean what you said. Small or better is worth the extra second.",
                        recogniser.name()
                    ),
                    Where::Recognition,
                ));
            }
            (
                Spoken::new(Language::English),
                None,
                Some(Language::English),
            )
        }

        Translation::Models { source, target } => match route {
            None => {
                // Nothing can translate it, so the text stays as it was
                // recognised. This is the case that produced English read in a
                // German accent: the voice followed the target while the words
                // did not.
                advice.push(Advice::serious(
                    format!(
                        "No model is installed for {source} to {target}, so your own words will \
                         be spoken untranslated."
                    ),
                    Where::Translate,
                ));
                (Spoken::new(heard), None, Some(target))
            }
            Some(route) if route.source() != source || route.target() != target => {
                // A route for a different pair is a caller mistake, and acting
                // on it would translate into a language nobody asked for.
                advice.push(Advice::serious(
                    format!(
                        "The installed chain translates {route}, which is not {source} to \
                         {target}. Speaking your own words untranslated instead."
                    ),
                    Where::Translate,
                ));
                (Spoken::new(heard), None, Some(target))
            }
            Some(route) => {
                if !route.is_direct() {
                    let via: Vec<String> = route
                        .hops()
                        .iter()
                        .rev()
                        .skip(1)
                        .rev()
                        .map(|hop| hop.target().to_string())
                        .collect();
                    advice.push(Advice::note(
                        format!(
                            "No direct model for {source} to {target}, so it goes through {}. \
                             Each hop compounds the errors of the one before it.",
                            via.join(", then ")
                        ),
                        Where::Translate,
                    ));
                }
                (Spoken::new(target), Some(route), Some(target))
            }
        },
    }
}

/// Decide which voice speaks, and whether it can say what it is about to be
/// given.
///
/// Three independent questions, reported independently. In 0.7 they were an
/// if/else, so a voice this build could not pronounce hid the fact that it was
/// *also* the wrong language — install the pack and only then find out about
/// the second problem. One problem masking another is the same shape as
/// everything else this module exists to prevent.
fn settle_voice(
    chosen: Option<&str>,
    library: &[Voice],
    spoken: Spoken,
    advice: &mut Vec<Advice>,
) -> Option<String> {
    let Some(key) = chosen else {
        advice.push(Advice::serious(
            "No voice is chosen, so there is nothing to speak with. The voice library can fetch \
             one."
                .to_owned(),
            Where::Voice,
        ));
        return None;
    };

    let Some(voice) = library.iter().find(|one| one.key() == key) else {
        // 0.7 loaded whichever voice sorted first here and left the setting
        // pointing at the absent one, so every later language check reasoned
        // about a voice that was not the one speaking.
        advice.push(Advice::serious(
            format!(
                "The chosen voice {key:?} is not installed, so nothing will be spoken."
            ),
            Where::Voice,
        ));
        return None;
    };

    if let Speakable::No(why) = voice.speakable() {
        advice.push(Advice::serious(
            format!("{key} will not load: {why}"),
            Where::Voice,
        ));
    }

    // An unknown language says nothing. A voice built in the Studio carries no
    // language at all, and guessing produced a wrong warning on every one.
    if let Some(speaks) = voice.speaks()
        && speaks != spoken.language()
    {
        let fix = library
            .iter()
            .find(|one| one.speaks() == Some(spoken.language()) && one.is_speakable())
            .map_or_else(
                || "; the voice library can fetch one.".to_owned(),
                |one| format!(" (use {}).", one.key()),
            );
        advice.push(Advice::serious(
            format!(
                "{key} speaks {speaks}, but the text reaching it will be in {}. It will \
                     mispronounce every word{fix}",
                spoken.language()
            ),
            Where::Voice,
        ));
    }

    Some(key.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::RawSettings;

    fn settings(toml: &str) -> Settings {
        toml::from_str::<RawSettings>(toml)
            .expect("the fixture is valid TOML")
            .parse()
            .0
    }

    fn voice(key: &str, speaks: Language) -> Voice {
        Voice::new(key, Some(speaks), Speakable::Yes)
    }

    fn english_library() -> Vec<Voice> {
        vec![voice("en_amy", Language::English)]
    }

    #[test]
    fn the_plain_case_has_nothing_to_say() {
        let plan = build(
            &settings(r#"voice = "en_amy""#),
            &Recogniser::from_name("small"),
            &english_library(),
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert!(plan.is_clean(), "{:?}", plan.advice());
        assert_eq!(plan.heard().language(), Language::English);
        assert_eq!(plan.spoken().language(), Language::English);
        assert_eq!(plan.task(), WhisperTask::Transcribe);
        assert_eq!(plan.summary(), "Speaking English as recognised");
    }

    /// The bug the whole module exists for. The voice follows the *words*, not
    /// the target — so with no model installed the German voice is wrong and
    /// the English one is right, which is the opposite of what 0.7 decided.
    #[test]
    fn with_no_model_the_words_stay_in_the_source_language() {
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "en"
                target = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("small"),
            &english_library(),
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(
            plan.spoken().language(),
            Language::English,
            "untranslated words are still English"
        );
        assert!(plan.is_serious(), "and the user has to be told");
        assert!(
            plan.advice()
                .iter()
                .all(|a| !a.text().contains("mispronounce")),
            "the English voice is the RIGHT one here: {:?}",
            plan.advice()
        );
        assert!(plan.summary().contains("No model"), "{}", plan.summary());
    }

    /// And with a model installed, the same settings make the English voice the
    /// wrong one. Two opposite verdicts from one question, which is why it is
    /// asked in one place.
    #[test]
    fn with_a_model_the_voice_has_to_follow_the_target() {
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "en"
                target = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("small"),
            &english_library(),
            Some(Route::direct(Language::English, Language::German)),
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(plan.spoken().language(), Language::German);
        assert!(
            plan.advice()
                .iter()
                .any(|a| a.text().contains("mispronounce")),
            "{:?}",
            plan.advice()
        );
        assert_eq!(plan.summary(), "Translating English -> German");
    }

    /// The 0.7 report that started all of this: a Japanese voice reported as
    /// "not an English voice" while translating English INTO Japanese.
    #[test]
    fn translating_into_a_language_makes_that_languages_voice_correct() {
        let library = vec![voice("ja_kokoro", Language::Japanese)];
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "en"
                target = "ja"
                voice = "ja_kokoro"
                "#,
            ),
            &Recogniser::from_name("small"),
            &library,
            Some(Route::direct(Language::English, Language::Japanese)),
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert!(plan.is_clean(), "{:?}", plan.advice());
    }

    #[test]
    fn a_suggested_replacement_voice_is_one_that_is_installed() {
        let library = vec![
            voice("en_amy", Language::English),
            voice("de_thorsten", Language::German),
        ];
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "en"
                target = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("small"),
            &library,
            Some(Route::direct(Language::English, Language::German)),
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert!(
            plan.advice()
                .iter()
                .any(|a| a.text().contains("de_thorsten")),
            "the fix has to name a voice that exists: {:?}",
            plan.advice()
        );
    }

    /// The plan names the device, and says why when it is the processor: a
    /// report that reads "streaming stopped on this machine" about a machine
    /// with a graphics card needs that line, and it was not there.
    #[test]
    fn the_plan_says_where_it_runs_and_why() {
        let (settings, _advice) = RawSettings::default().parse();
        let recogniser = Recogniser::from_name("base.en");
        let not_built = build(
            &settings,
            &recogniser,
            &[],
            None,
            RunsOn::Processor(WhyProcessor::NotBuiltIn),
        );
        let said: Vec<String> = not_built
            .facts()
            .into_iter()
            .filter(|(name, _)| *name == "runs on")
            .map(|(_, value)| value)
            .collect();
        assert_eq!(
            said,
            vec!["processor (this build was compiled without CUDA)".to_owned()]
        );
        let card = build(&settings, &recogniser, &[], None, RunsOn::GraphicsCard);
        assert!(
            card.describe()
                .iter()
                .any(|line| line.contains("graphics card"))
        );
    }

    /// The plan and the synthesiser have to agree about which voice is
    /// speaking. Without an override the plan reads the settings, and a
    /// `--voice` on the command line would preview a voice that was not going
    /// to be used — 0.7's settings window did exactly that.
    #[test]
    fn an_overridden_voice_is_the_one_the_plan_talks_about() {
        let library = vec![
            voice("en_amy", Language::English),
            voice("de_thorsten", Language::German),
        ];
        let settings = settings(r#"voice = "en_amy""#);
        let recogniser = Recogniser::from_name("small");

        let on = RunsOn::Processor(WhyProcessor::Chosen);
        let as_configured = build(&settings, &recogniser, &library, None, on);
        assert_eq!(as_configured.voice(), Some("en_amy"));
        assert!(as_configured.is_clean(), "{:?}", as_configured.advice());

        let previewed = with_voice(
            &settings,
            &recogniser,
            &library,
            None,
            on,
            Some("de_thorsten"),
        );
        assert_eq!(previewed.voice(), Some("de_thorsten"));
        assert!(
            previewed.is_serious(),
            "a German voice reading English is the thing to warn about"
        );
    }

    /// A voice with no declared language is a Studio voice. Guessing produced a
    /// wrong warning on every one of them in 0.7.
    #[test]
    fn a_voice_with_no_declared_language_is_not_second_guessed() {
        let library = vec![Voice::new("mine", None, Speakable::Yes)];
        let plan = build(
            &settings(r#"voice = "mine""#),
            &Recogniser::from_name("small"),
            &library,
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert!(plan.is_clean(), "{:?}", plan.advice());
    }

    /// Two problems, reported separately. In 0.7 the first hid the second, so
    /// fixing it revealed a new one that had been there all along.
    #[test]
    fn a_voice_that_will_not_load_does_not_hide_a_wrong_language() {
        let library = vec![Voice::new(
            "de_broken",
            Some(Language::German),
            Speakable::No("the phoneme map will not parse".to_owned()),
        )];
        let plan = build(
            &settings(r#"voice = "de_broken""#),
            &Recogniser::from_name("small"),
            &library,
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(
            plan.advice().len(),
            2,
            "one problem must not mask the other: {:?}",
            plan.advice()
        );
    }

    /// 0.7 loaded whichever voice sorted first and left the setting pointing at
    /// the absent one, so every later language check reasoned about a voice
    /// that was not the one speaking.
    #[test]
    fn a_voice_that_is_not_installed_is_refused_not_substituted() {
        let plan = build(
            &settings(r#"voice = "de_thorsten""#),
            &Recogniser::from_name("small"),
            &english_library(),
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(plan.voice(), None);
        assert!(plan.is_serious());
    }

    #[test]
    fn an_english_only_model_cannot_hear_german() {
        let plan = build(
            &settings(
                r#"
                speaking = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("small.en"),
            &english_library(),
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert!(
            plan.advice()
                .iter()
                .any(|a| a.is_serious() && a.at() == Where::Recognition),
            "{:?}",
            plan.advice()
        );
    }

    #[test]
    fn a_small_model_is_not_asked_to_translate_quietly() {
        let plan = build(
            &settings(
                r#"
                translate = "recogniser"
                speaking = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("base"),
            &english_library(),
            None,
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(plan.task(), WhisperTask::Translate);
        assert_eq!(plan.spoken().language(), Language::English);
        assert!(
            plan.advice().iter().any(|a| a.text().contains("base")),
            "{:?}",
            plan.advice()
        );
    }

    #[test]
    fn a_pivot_route_says_what_it_goes_through() {
        let route = Route::new(vec![
            Hop::new(Language::Japanese, Language::English),
            Hop::new(Language::English, Language::German),
        ])
        .expect("the hops join up");
        let library = vec![voice("de_thorsten", Language::German)];
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "ja"
                target = "de"
                voice = "de_thorsten"
                "#,
            ),
            &Recogniser::from_name("small"),
            &library,
            Some(route),
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(plan.spoken().language(), Language::German);
        assert!(
            plan.advice().iter().any(|a| a.text().contains("English")),
            "the pivot has to be named: {:?}",
            plan.advice()
        );
        assert!(!plan.is_serious(), "a pivot is worse, not wrong");
    }

    /// A chain for the wrong pair would translate into a language nobody asked
    /// for. It is refused rather than used.
    #[test]
    fn a_route_for_the_wrong_pair_is_refused() {
        let plan = build(
            &settings(
                r#"
                translate = "models"
                speaking = "en"
                target = "de"
                voice = "en_amy"
                "#,
            ),
            &Recogniser::from_name("small"),
            &english_library(),
            Some(Route::direct(Language::English, Language::French)),
            RunsOn::Processor(WhyProcessor::Chosen),
        );
        assert_eq!(plan.spoken().language(), Language::English);
        assert!(plan.is_serious());
    }

    /// A direct model always wins. A pivot costs a second forward pass and
    /// compounds the first one's errors, so it is a fallback rather than a
    /// design.
    #[test]
    fn a_direct_model_beats_a_pivot() {
        let installed = [
            Hop::new(Language::German, Language::English),
            Hop::new(Language::English, Language::French),
            Hop::new(Language::German, Language::French),
        ];
        let found = route(
            &installed,
            Language::German,
            Language::French,
            Language::English,
        )
        .expect("a direct model is installed");
        assert!(found.is_direct(), "it pivoted past a direct model: {found}");
    }

    #[test]
    fn a_pivot_is_used_when_there_is_no_direct_model() {
        let installed = [
            Hop::new(Language::Japanese, Language::English),
            Hop::new(Language::English, Language::German),
        ];
        let found = route(
            &installed,
            Language::Japanese,
            Language::German,
            Language::English,
        )
        .expect("two hops are installed");
        assert!(!found.is_direct());
        assert_eq!(found.source(), Language::Japanese);
        assert_eq!(found.target(), Language::German);
        assert_eq!(found.hops().len(), 2);
    }

    /// Nothing installed is a real answer, not a silence. The plan turns it
    /// into "your own words will be spoken untranslated".
    #[test]
    fn no_route_is_none_rather_than_a_guess() {
        let installed = [Hop::new(Language::English, Language::German)];
        assert!(
            route(
                &installed,
                Language::Japanese,
                Language::Korean,
                Language::English
            )
            .is_none()
        );
    }

    /// Translating a language into itself is nothing to do, and a "route" of
    /// zero hops is not a route.
    #[test]
    fn a_language_into_itself_needs_no_route() {
        let installed = [Hop::new(Language::English, Language::English)];
        assert!(
            route(
                &installed,
                Language::English,
                Language::English,
                Language::English
            )
            .is_none()
        );
    }

    /// Pivoting through one of the two ends is not a pivot — it is the direct
    /// model that was already looked for and is not there.
    #[test]
    fn the_pivot_cannot_be_one_of_the_ends() {
        let installed = [Hop::new(Language::German, Language::English)];
        assert!(
            route(
                &installed,
                Language::German,
                Language::French,
                Language::French
            )
            .is_none()
        );
    }

    #[test]
    fn a_route_has_to_join_up() {
        let broken = Route::new(vec![
            Hop::new(Language::Japanese, Language::English),
            Hop::new(Language::German, Language::French),
        ]);
        assert!(
            broken.is_err(),
            "a chain that does not chain is not a route"
        );
        assert!(Route::new(Vec::new()).is_err(), "and neither is nothing");
    }

    #[test]
    fn a_model_name_says_what_it_can_do() {
        assert_eq!(Recogniser::from_name("large-v3").grade(), Grade::Large);
        assert_eq!(Recogniser::from_name("small.en").grade(), Grade::Small);
        assert_eq!(
            Recogniser::from_name("small.en").understands(),
            Understands::EnglishOnly
        );
        assert_eq!(
            Recogniser::from_name("small").understands(),
            Understands::AnyLanguage
        );
        assert!(!Recogniser::from_name("base").grade().translates_well());
        assert!(Recogniser::from_name("small").grade().translates_well());
    }

    /// A model we cannot judge gets no warnings at all, rather than a guess.
    /// A wrong warning about a working setup teaches people to ignore the
    /// panel, which is worse than saying nothing.
    #[test]
    fn a_model_we_do_not_recognise_is_not_guessed_about() {
        let recogniser = Recogniser::from_name("my-converted-model");
        assert_eq!(recogniser.grade(), Grade::Unknown);
        assert!(recogniser.grade().translates_well());
        assert_eq!(recogniser.understands(), Understands::AnyLanguage);
    }

    /// The 0.7 asset worth porting first: every combination of the things that
    /// change what the app does, checked for coherence. It caught three shipped
    /// bugs, and it runs on a machine that has downloaded nothing.
    #[test]
    fn the_mode_matrix_is_coherent_everywhere() {
        let triggers = ["ptt", "vad", "both"];
        let recognitions = ["sentence", "streaming"];
        let methods = ["off", "models", "recogniser"];
        let models = ["tiny", "base.en", "small", "large-v3", "my-own"];
        let voices = [Language::English, Language::German, Language::Japanese];
        let sources = [Language::English, Language::German, Language::Japanese];
        let targets = [Language::English, Language::German, Language::Japanese];
        let mut checked = 0_u32;

        for trigger in triggers {
            for recognition in recognitions {
                for method in methods {
                    for model in models {
                        for source in sources {
                            for target in targets {
                                for speaks in voices {
                                    let settings = settings(&format!(
                                        r#"
                                        trigger = "{trigger}"
                                        recognition = "{recognition}"
                                        translate = "{method}"
                                        speaking = "{}"
                                        target = "{}"
                                        voice = "the_voice"
                                        "#,
                                        source.code(),
                                        target.code(),
                                    ));
                                    let library = vec![voice("the_voice", speaks)];
                                    // Three ways the translation models can
                                    // stand: a direct pair, a pivot through
                                    // English, and nothing at all. The last is
                                    // the one that flips the voice verdict, and
                                    // it is the case 0.7 got backwards.
                                    for installed in [
                                        Vec::new(),
                                        vec![Hop::new(source, target)],
                                        vec![
                                            Hop::new(source, Language::English),
                                            Hop::new(Language::English, target),
                                        ],
                                    ] {
                                        let found = route(
                                            &installed,
                                            source,
                                            target,
                                            Language::English,
                                        );
                                        let plan = build(
                                            &settings,
                                            &Recogniser::from_name(model),
                                            &library,
                                            found,
                                            RunsOn::Processor(WhyProcessor::Chosen),
                                        );
                                        assert_coherent(&plan, speaks);
                                        checked = checked.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 7_290, "the matrix has to actually run");
    }

    /// What "coherent" means, in one place.
    fn assert_coherent(plan: &Plan, voice_speaks: Language) {
        let where_ = format!("{:?}", plan.describe());

        // Every piece of advice names somewhere to go and says something.
        for one in plan.advice() {
            assert!(!one.text().is_empty(), "empty advice in {where_}");
            assert!(
                one.to_string().ends_with(')'),
                "advice with no location: {one} in {where_}"
            );
        }

        // Serious advice sorts first, so a renderer that truncates keeps the
        // one that matters.
        let mut seen_note = false;
        for one in plan.advice() {
            if one.is_serious() {
                assert!(!seen_note, "serious advice sorted below a note in {where_}");
            } else {
                seen_note = true;
            }
        }

        // THE property. If the voice speaks a different language from the text
        // it is about to be handed, the user is told. No combination may be
        // quietly wrong.
        if voice_speaks != plan.spoken().language() {
            assert!(
                plan.is_serious(),
                "silently mispronouncing everything in {where_}"
            );
        }

        // Translating both ways at once is what 0.7 could write down.
        assert!(
            !(plan.task() == WhisperTask::Translate && plan.translation().needs_chain()),
            "translating twice in {where_}"
        );

        // The recogniser only ever produces English, so that is what has to
        // reach the voice when it is the one translating.
        if plan.task() == WhisperTask::Translate {
            assert_eq!(
                plan.spoken().language(),
                Language::English,
                "the recogniser cannot produce anything else, in {where_}"
            );
        }

        // A route that is loaded has to end in the language the plan claims
        // will be spoken. This is the check that fails if `settle_output` ever
        // follows the target rather than the words.
        if let Some(route) = plan.route() {
            assert_eq!(
                route.target(),
                plan.spoken().language(),
                "the chain and the plan disagree in {where_}"
            );
            assert_eq!(
                route.source(),
                plan.heard().language(),
                "the chain does not start where the speech does, in {where_}"
            );
        }

        // Streaming is never planned under a trigger that cannot start it.
        if plan.recognition() == RecognitionMode::Streaming {
            assert!(
                plan.trigger().detects_speech(),
                "streaming with nothing to start it in {where_}"
            );
        }

        // The summary is what a user reads. It must never be empty, and must
        // never claim a translation that is not happening.
        assert!(!plan.summary().is_empty(), "no summary in {where_}");
        if plan.translation() == Translation::Off {
            assert!(
                !plan.summary().starts_with("Translating"),
                "summary claims a translation that is off: {where_}"
            );
        }
    }
}
