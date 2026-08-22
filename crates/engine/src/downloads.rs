//! What is installed, what can be downloaded, and fetching or removing one
//! thing.
//!
//! # Why this is in the engine, not the window
//!
//! The Models page shows two lists — what is installed, with a Remove button
//! on each row, and what is available, with a Fetch button — and *which* rows,
//! what each says, whether it counts as installed, and what fetching or
//! removing one means are policy, the same whichever interface asks. So the
//! lists are built here, from what is on disk and from what the sources
//! publish, and the window renders rows.
//!
//! # Nothing contacts a server on its own
//!
//! The installed list costs no request. The available list is what three
//! sources publish *right now* — the hub's listing of converted Whisper
//! models, Piper's manifest of voices, and the release page's manifest of
//! translation pairs — and asking them happens only when a person presses
//! the button for it. Until then the page says so. Fetching anything is
//! likewise a press.
//!
//! # Installed means what it says, as far as it can be said cheaply
//!
//! A voice is installed when it is in the proved catalogue — loaded, not
//! merely present. A translation pair is installed when its directory has a
//! loadable layout. A recognition model is installed when it is a directory
//! under the models directory, graded by its name the way the plan grades it:
//! proving one means loading a Whisper model, which is seconds per row, so
//! presence-with-a-name is the honest limit of a page that redraws. A model
//! somebody put there by hand is listed too — it is installed, whatever this
//! build knows about it.

use std::fmt;
use std::path::Path;

use voice2tts_core::language::Language;
use voice2tts_core::plan::{Grade, Plan, Recogniser, Understands};
use voice2tts_core::settings::Settings;
use voice2tts_fetch::catalogue;
use voice2tts_fetch::fetch::Progress;
use voice2tts_fetch::library;
use voice2tts_models::runtime::Onnx;
use voice2tts_models::translate::{self, Available};

use crate::places::Places;

/// What a background fetch is doing, or has finished doing.
///
/// Sent from the worker thread one at a time, so the interface can say which
/// download is running rather than sitting on "please wait". Data only — the
/// sentence for each variant is the interface's own. Shared with the first
/// run, which is a sequence of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// Something is being fetched, and this is what.
    Fetching(String),
    /// How far the thing being fetched has got.
    ///
    /// Sent every megabyte or so, so the page shows a number that moves
    /// rather than a word that sits there for the length of a gigabyte.
    Progress {
        /// What is being fetched, as [`Step::Fetching`] named it.
        what: String,
        /// Bytes so far.
        done: u64,
        /// Bytes in all, when the server said.
        total: Option<u64>,
    },
    /// It is here and loads.
    Ready {
        /// The voice this fetch installed and proved, when it was a voice.
        ///
        /// Carried so the engine decides which voice a fresh install gets
        /// and the interface only applies the answer — the window used to
        /// pick "the first voice in the list" for itself afterwards, which
        /// happened to agree and had no reason to keep agreeing.
        fetched_voice: Option<String>,
    },
    /// It stopped, and this is why.
    Stopped(String),
}

/// The three kinds of thing the page lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A converted Whisper model.
    Recogniser,
    /// A Piper voice.
    Voice,
    /// An OPUS-MT translation pair.
    Translation,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Recogniser => "recognition model",
            Self::Voice => "voice",
            Self::Translation => "translation pair",
        })
    }
}

/// One thing on the page: installed, or available to fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Row {
    kind: Kind,
    key: String,
    label: String,
    detail: String,
    megabytes: u32,
    installed: bool,
}

impl Row {
    /// Which kind of thing it is.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// What to ask [`fetch`] or [`remove`] for: the model or voice key, or
    /// `en_de`.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// What the row is called, for a person.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// A second line: what it is good for, or which language.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }

    /// Roughly how big the download is. Zero when the source did not say,
    /// and for installed rows, where the question is moot.
    #[must_use]
    pub const fn megabytes(&self) -> u32 {
        self.megabytes
    }

    /// Whether it is already here and usable.
    #[must_use]
    pub const fn is_installed(&self) -> bool {
        self.installed
    }
}

/// What is already on disk, as the lists need to know it.
///
/// Built by [`Have::look`] rather than discovered inside the list builders,
/// so those are pure functions of their inputs and the tests can say "these
/// three voices are installed" without a disk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Have {
    voices: Vec<String>,
    models: Vec<String>,
    pairs: Vec<String>,
}

impl Have {
    /// What is installed, by key.
    ///
    /// `voices` are the *proved* keys — the ones the voice catalogue loaded —
    /// and `models` the directory names under the models directory, both as
    /// the window already knows them. The translation pairs are read here,
    /// from the loadable layouts under the translations directory.
    #[must_use]
    pub fn look(places: &Places, voices: Vec<String>, models: Vec<String>) -> Self {
        let pairs = translate::installed(&places.translations())
            .iter()
            .map(|one| one.hop().to_string())
            .collect();
        Self {
            voices,
            models,
            pairs,
        }
    }

    /// Exactly these, for tests and for callers that already know.
    #[must_use]
    pub const fn exactly(
        voices: Vec<String>,
        models: Vec<String>,
        pairs: Vec<String>,
    ) -> Self {
        Self {
            voices,
            models,
            pairs,
        }
    }
}

/// What the three sources publish, as of the moment somebody asked.
///
/// Each list is what its source answered; a source that did not answer is
/// an empty list *and* a sentence in [`Published::ask`]'s second return, so
/// the page can say "the hub could not be reached" over an empty section
/// rather than an empty section that looks like "nothing exists".
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Published {
    models: Vec<catalogue::Published>,
    voices: Vec<library::PublishedVoice>,
    pairs: Vec<Available>,
}

impl Published {
    /// Ask all three sources now.
    ///
    /// Three requests (and a short one per model for the hub), on a worker
    /// thread, from a button. The sentences are what to show for each source
    /// that could not be asked; an empty `Vec` means all three answered.
    #[must_use]
    pub fn ask() -> (Self, Vec<String>) {
        let mut trouble = Vec::new();
        let models = catalogue::published().unwrap_or_else(|why| {
            trouble.push(format!("Recognition models could not be listed: {why}"));
            Vec::new()
        });
        let voices = library::published().unwrap_or_else(|why| {
            trouble.push(format!("Voices could not be listed: {why}"));
            Vec::new()
        });
        let pairs = translate::published().unwrap_or_else(|why| {
            trouble.push(format!("Translation pairs could not be listed: {why}"));
            Vec::new()
        });
        (
            Self {
                models,
                voices,
                pairs,
            },
            trouble,
        )
    }

    /// Exactly these, for tests.
    #[must_use]
    pub const fn exactly(
        models: Vec<catalogue::Published>,
        voices: Vec<library::PublishedVoice>,
        pairs: Vec<Available>,
    ) -> Self {
        Self {
            models,
            voices,
            pairs,
        }
    }
}

/// Everything installed, recognition models first, then voices, then
/// translation pairs. Pure: one answer for one [`Have`], nothing read.
///
/// `published` only lends a voice its language line: a voice this build's
/// table does not know is still installed, and the manifest — when somebody
/// has asked for it — can say what it speaks.
#[must_use]
pub fn installed(have: &Have, published: Option<&Published>) -> Vec<Row> {
    let mut rows = Vec::new();
    for key in &have.models {
        rows.push(Row {
            kind: Kind::Recogniser,
            key: key.clone(),
            label: key.clone(),
            detail: describe_model(&Recogniser::from_name(key.as_str())),
            megabytes: 0,
            installed: true,
        });
    }
    for key in &have.voices {
        let detail = library::offered(key)
            .map(|one| one.speaks().name().to_owned())
            .or_else(|| {
                published?
                    .voices
                    .iter()
                    .find(|one| one.key() == key)
                    .map(|one| format!("{}, {}", one.language(), one.quality()))
            })
            .unwrap_or_default();
        rows.push(Row {
            kind: Kind::Voice,
            key: key.clone(),
            label: key.clone(),
            detail,
            megabytes: 0,
            installed: true,
        });
    }
    for key in &have.pairs {
        rows.push(Row {
            kind: Kind::Translation,
            key: key.clone(),
            label: pair_label_of(key),
            detail: String::new(),
            megabytes: 0,
            installed: true,
        });
    }
    rows
}

/// Everything published that is not already installed, in the same order.
///
/// Empty until somebody has asked — the page says so. Pure.
#[must_use]
pub fn available(have: &Have, published: &Published) -> Vec<Row> {
    let mut rows = Vec::new();
    for model in &published.models {
        if have.models.iter().any(|one| one == model.key()) {
            continue;
        }
        rows.push(Row {
            kind: Kind::Recogniser,
            key: model.key().to_owned(),
            label: model.key().to_owned(),
            detail: describe_model(&Recogniser::from_name(model.key())),
            megabytes: model.megabytes(),
            installed: false,
        });
    }
    for voice in &published.voices {
        if have.voices.iter().any(|one| one == voice.key()) {
            continue;
        }
        rows.push(Row {
            kind: Kind::Voice,
            key: voice.key().to_owned(),
            label: voice.key().to_owned(),
            detail: format!("{}, {}", voice.language(), voice.quality()),
            megabytes: voice.megabytes(),
            installed: false,
        });
    }
    for pair in &published.pairs {
        let key = format!("{}_{}", pair.source, pair.target);
        if have.pairs.contains(&key) {
            continue;
        }
        rows.push(Row {
            kind: Kind::Translation,
            label: pair_label(pair),
            detail: pair_detail(pair),
            megabytes: u32::try_from(pair.bytes / 1_000_000).unwrap_or(u32::MAX),
            installed: false,
            key,
        });
    }
    rows
}

/// What a model is good for, in one line: its size's worth, and whether it
/// can translate at all.
///
/// The `.en` models are the trap: `small.en` is the size that translates
/// usefully and cannot translate a word — it has no task token — so the
/// line says so rather than letting the size promise something the model
/// cannot do.
fn describe_model(model: &Recogniser) -> String {
    let speed = match model.grade() {
        Grade::Tiny => "fastest, hears worst",
        Grade::Base => "quick",
        Grade::Small => "the first size that translates usefully",
        Grade::Medium => "better again, about three times the cost of small",
        Grade::Large => "the best available, and the slowest",
        Grade::Unknown => "a model this build does not grade",
    };
    match (model.understands(), model.grade().translates_well()) {
        (Understands::EnglishOnly, _) => {
            format!("{speed}; English only, and cannot translate")
        }
        (Understands::AnyLanguage, true) => speed.to_owned(),
        (Understands::AnyLanguage, false) => {
            format!("{speed}; too small to translate well")
        }
    }
}

/// `English → German`, or the codes when a language is not one this build
/// names.
fn pair_label(pair: &Available) -> String {
    format!(
        "{} → {}",
        language_name(&pair.source),
        language_name(&pair.target)
    )
}

/// The same, from an installed pair's directory name, `en_de`.
fn pair_label_of(key: &str) -> String {
    match key.split_once('_') {
        Some((source, target)) => {
            format!("{} → {}", language_name(source), language_name(target))
        }
        None => key.to_owned(),
    }
}

/// A language's name, or its code when this build does not name it.
fn language_name(code: &str) -> String {
    Language::parse(code).map_or_else(|_| code.to_owned(), |one| one.name().to_owned())
}

/// Where a pair came from and under what licence, when the manifest says.
fn pair_detail(pair: &Available) -> String {
    match (pair.origin.is_empty(), pair.licence.is_empty()) {
        (true, true) => String::new(),
        (false, true) => pair.origin.clone(),
        (true, false) => pair.licence.clone(),
        (false, false) => format!("{}, {}", pair.origin, pair.licence),
    }
}

/// Fetch one thing and prove it, reporting as it goes.
///
/// Runs on a worker thread; `say` is how it reports. Every fetch is skipped
/// when what it fetches is already there and correct, so pressing the button
/// twice is nearly free and pressing it after a failure resumes.
///
/// `published` is what the page listed, passed back so the thing can be
/// found by its key without asking the server again. A key the published
/// lists do not have is looked up in the tables compiled into the app, which
/// is how the first run's defaults stay fetchable offline.
pub fn fetch<S: Fn(Step)>(
    places: &Places,
    runtime: Onnx,
    kind: Kind,
    key: &str,
    published: &Published,
    say: &S,
) {
    match kind {
        Kind::Recogniser => fetch_model(places, key, published, say),
        Kind::Voice => fetch_voice(places, runtime, key, published, say),
        Kind::Translation => fetch_pair(places, key, &published.pairs, say),
    }
}

fn fetch_model<S: Fn(Step)>(places: &Places, key: &str, published: &Published, say: &S) {
    let what = format!("the {key} recognition model");
    let report = |piece: &str, progress: Progress| {
        say(Step::Progress {
            what: format!("{what} ({piece})"),
            done: progress.done(),
            total: progress.total(),
        });
    };
    let fetched = if let Some(model) = published.models.iter().find(|one| one.key() == key)
    {
        say(Step::Fetching(format!(
            "{what}, about {} MB",
            model.megabytes()
        )));
        model.fetch_reporting(&places.models(), &report)
    } else if let Some(offered) = catalogue::offered(key) {
        say(Step::Fetching(format!(
            "{what}, about {} MB",
            offered.megabytes()
        )));
        offered.fetch_reporting(&places.models(), &report)
    } else {
        say(Step::Stopped(format!(
            "{key:?} is not a recognition model the hub publishes or this build offers"
        )));
        return;
    };
    if let Err(why) = fetched {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Proved the way the plan proves it: the directory's name says what it
    // is, and every piece the source named is there. Loading it would be the
    // stronger claim, and the first session to use it makes that claim
    // loudly if it is false.
    if !complete(&places.model(key)) {
        say(Step::Stopped(format!(
            "{key} downloaded and a file is still missing from {}",
            places.model(key).display()
        )));
        return;
    }
    say(Step::Ready {
        fetched_voice: None,
    });
}

/// Whether a model directory holds what a converted Whisper model is made of.
///
/// The vocabulary goes by two names: the conversions this build offers ship
/// `vocabulary.txt`, and the hub's newer ones -- `large-v3`, the distil
/// models -- ship `vocabulary.json`. `CTranslate2` reads either.
pub(crate) fn complete(at: &Path) -> bool {
    ["config.json", "model.bin", "tokenizer.json"]
        .iter()
        .all(|piece| at.join(piece).is_file())
        && ["vocabulary.txt", "vocabulary.json"]
            .iter()
            .any(|piece| at.join(piece).is_file())
}

fn fetch_voice<S: Fn(Step)>(
    places: &Places,
    runtime: Onnx,
    key: &str,
    published: &Published,
    say: &S,
) {
    let what = format!("the {key} voice");
    let voices = places.voices();
    let report = |progress: Progress| {
        say(Step::Progress {
            what: what.clone(),
            done: progress.done(),
            total: progress.total(),
        });
    };
    let fetched = if let Some(voice) = published.voices.iter().find(|one| one.key() == key)
    {
        say(Step::Fetching(format!(
            "{what}, about {} MB",
            voice.megabytes()
        )));
        voice.fetch_reporting(&voices, &report)
    } else if let Some(voice) = library::offered(key) {
        say(Step::Fetching(format!(
            "{what}, about {} MB",
            voice.megabytes()
        )));
        voice.fetch_reporting(&voices, &report)
    } else {
        say(Step::Stopped(format!(
            "{key:?} is not a voice Piper publishes or this build offers"
        )));
        return;
    };
    if let Err(why) = fetched {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Proved by loading, which is what verifies the config -- see
    // `voice2tts_models::library`.
    let (catalogue, _advice) = voice2tts_models::voices::Catalogue::scan(&voices);
    let Some(installed) = catalogue.find(key) else {
        say(Step::Stopped(format!(
            "{key} downloaded and then would not scan"
        )));
        return;
    };
    if let Err(why) = voice2tts_models::synth::Synthesiser::load(installed, runtime) {
        say(Step::Stopped(why.to_string()));
        return;
    }
    say(Step::Ready {
        fetched_voice: Some(key.to_owned()),
    });
}

fn fetch_pair<S: Fn(Step)>(places: &Places, key: &str, published: &[Available], say: &S) {
    let Some(pair) = published
        .iter()
        .find(|one| format!("{}_{}", one.source, one.target) == key)
    else {
        say(Step::Stopped(format!(
            "{key:?} is not among the published translation pairs"
        )));
        return;
    };
    let what = format!("the {} translation pair", pair_label(pair));
    say(Step::Fetching(format!(
        "{what}, about {} MB",
        pair.bytes / 1_000_000
    )));
    // `install` checks the loadable layout itself -- that is its proof.
    let installed =
        translate::install_reporting(pair, &places.translations(), &|progress| {
            say(Step::Progress {
                what: what.clone(),
                done: progress.done(),
                total: progress.total(),
            });
        });
    match installed {
        Ok(_at) => say(Step::Ready {
            fetched_voice: None,
        }),
        Err(why) => say(Step::Stopped(why.to_string())),
    }
}

/// What a running session has loaded, so that [`remove`] can refuse it.
///
/// Built from the settings and the plan the session was *started* from — the
/// engine's own description of what it loaded — rather than from whatever the
/// settings say now, which may have changed since. Removing a model the
/// session is reading is not a clean failure: on Windows the open `model.bin`
/// survives `remove_dir_all`, the siblings do not, and what is left is a
/// directory [`installed`] still lists and the next start falls over on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct InUse {
    recogniser: Option<String>,
    voice: Option<String>,
    pairs: Vec<String>,
}

impl InUse {
    /// What a session started from these settings and this plan holds open.
    #[must_use]
    pub fn of(settings: &Settings, plan: &Plan) -> Self {
        let pairs = plan.route().map_or_else(Vec::new, |route| {
            route
                .hops()
                .iter()
                .map(|hop| format!("{}_{}", hop.source().code(), hop.target().code()))
                .collect()
        });
        Self::holding(
            Some(settings.model().to_owned()),
            plan.voice().map(str::to_owned),
            pairs,
        )
    }

    /// Nothing is running.
    #[must_use]
    pub const fn nothing() -> Self {
        Self {
            recogniser: None,
            voice: None,
            pairs: Vec::new(),
        }
    }

    /// Exactly these, named: for a caller that knows what is loaded without
    /// a plan to read it from.
    #[must_use]
    pub const fn holding(
        recogniser: Option<String>,
        voice: Option<String>,
        pairs: Vec<String>,
    ) -> Self {
        Self {
            recogniser,
            voice,
            pairs,
        }
    }

    /// Whether this thing is among what is loaded.
    fn holds(&self, kind: Kind, key: &str) -> bool {
        match kind {
            Kind::Recogniser => self.recogniser.as_deref() == Some(key),
            Kind::Voice => self.voice.as_deref() == Some(key),
            Kind::Translation => self.pairs.iter().any(|pair| pair == key),
        }
    }
}

/// Remove one installed thing.
///
/// Deletes exactly the files that thing is made of — a model's directory, a
/// voice's two files, a pair's directory — and refuses a key that is not a
/// plain name, because a key with a path in it would delete something else.
/// Refuses, too, anything the running session holds open ([`InUse`]): the
/// rule lives here rather than in the window, because the engine is what
/// knows what a session loaded.
///
/// # Errors
///
/// A sentence naming what could not be removed and why — including "stop the
/// session first".
pub fn remove(
    places: &Places,
    kind: Kind,
    key: &str,
    in_use: &InUse,
) -> Result<(), String> {
    if key.is_empty() || key.contains(['/', '\\']) || key.contains("..") {
        return Err(format!("{key:?} is not the name of something installed"));
    }
    if in_use.holds(kind, key) {
        return Err(format!(
            "{key} is in use by the running session; stop it first, then remove it"
        ));
    }
    let could_not = |at: &Path, why: std::io::Error| {
        format!("{} could not be removed: {why}", at.display())
    };
    match kind {
        Kind::Recogniser => {
            let at = places.model(key);
            std::fs::remove_dir_all(&at).map_err(|why| could_not(&at, why))?;
        }
        Kind::Voice => {
            for file in [format!("{key}.onnx"), format!("{key}.onnx.json")] {
                let at = places.voices().join(file);
                if at.is_file() {
                    std::fs::remove_file(&at).map_err(|why| could_not(&at, why))?;
                }
            }
        }
        Kind::Translation => {
            let at = places.translations().join(key);
            std::fs::remove_dir_all(&at).map_err(|why| could_not(&at, why))?;
        }
    }
    tracing::info!(%kind, key, "removed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(source: &str, target: &str) -> Available {
        serde_json::from_str(&format!(
            r#"{{"source": "{source}", "target": "{target}", "asset": "x.zip",
                "bytes": 300000000, "sha256": "00", "origin": "Helsinki-NLP",
                "licence": "CC-BY 4.0"}}"#
        ))
        .expect("a pair as the manifest writes it")
    }

    fn scratch(name: &str) -> Places {
        let dir = std::env::temp_dir().join("voice2tts-tests").join(name);
        let _ignored = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        Places::at(dir).expect("a writable root")
    }

    /// Everything on disk is a row — including a model this build has never
    /// heard of, because it is installed whatever we know about it — and the
    /// available list is empty until somebody asks.
    #[test]
    fn installed_lists_everything_on_disk_and_available_waits_to_be_asked() {
        let have = Have::exactly(
            vec!["en_US-hfc_male-medium".to_owned(), "narator".to_owned()],
            vec!["base".to_owned(), "somebody-elses-model".to_owned()],
            vec!["en_de".to_owned()],
        );
        let rows = installed(&have, None);
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(Row::is_installed));
        let unknown = rows
            .iter()
            .find(|row| row.key() == "somebody-elses-model")
            .expect("listed even though ungraded");
        assert!(
            unknown.detail().contains("does not grade"),
            "{}",
            unknown.detail()
        );
        let pair = rows
            .iter()
            .find(|row| row.kind() == Kind::Translation)
            .expect("the pair");
        assert_eq!(pair.label(), "English → German");

        assert!(available(&have, &Published::default()).is_empty());
    }

    /// The available list is what the sources published, minus what is
    /// already here, with languages spelled for people.
    #[test]
    fn available_is_the_published_list_minus_the_installed() {
        let have = Have::exactly(Vec::new(), Vec::new(), vec!["en_de".to_owned()]);
        let published = Published::exactly(
            Vec::new(),
            Vec::new(),
            vec![pair("en", "de"), pair("en", "ja")],
        );
        let rows = available(&have, &published);
        assert_eq!(
            rows.len(),
            1,
            "the installed pair must not be offered again"
        );
        let japanese = rows.first().expect("one");
        assert_eq!(japanese.label(), "English → Japanese");
        assert_eq!(japanese.megabytes(), 300);
        assert!(japanese.detail().contains("Helsinki-NLP"));
        assert!(!japanese.is_installed());
    }

    /// The grade line says the one thing that matters about size: whether
    /// it can be trusted to translate.
    #[test]
    fn small_models_say_they_cannot_translate() {
        assert!(
            describe_model(&Recogniser::from_name("base"))
                .contains("too small to translate")
        );
        assert!(!describe_model(&Recogniser::from_name("small")).contains("too small"));
        // And the `.en` trap: the right size, and it cannot translate a word.
        let english_only = describe_model(&Recogniser::from_name("small.en"));
        assert!(english_only.contains("cannot translate"), "{english_only}");
    }

    /// A fetch for something nobody offers stops and says so, rather than
    /// reporting Ready for nothing.
    #[test]
    fn fetching_an_unknown_key_stops_with_its_name() {
        let places = scratch("downloads-unknown");
        let nothing = Published::default();

        let said = std::cell::RefCell::new(Vec::new());
        fetch_model(&places, "no-such-model", &nothing, &|step| {
            said.borrow_mut().push(step);
        });
        let said = said.into_inner();
        assert!(
            matches!(said.as_slice(), [Step::Stopped(why)] if why.contains("no-such-model")),
            "{said:?}"
        );

        let said_of_pair = std::cell::RefCell::new(Vec::new());
        fetch_pair(&places, "xx_yy", &[], &|step| {
            said_of_pair.borrow_mut().push(step);
        });
        assert!(
            matches!(said_of_pair.into_inner().as_slice(), [Step::Stopped(_)]),
            "an unpublished pair should stop"
        );
    }

    /// Removal deletes exactly the thing's files, and refuses a key that is
    /// not a plain name.
    #[test]
    fn removing_deletes_the_things_files_and_nothing_else() {
        let places = scratch("downloads-remove");
        let voices = places.voices();
        std::fs::write(voices.join("gone-medium.onnx"), b"weights").expect("writable");
        std::fs::write(voices.join("gone-medium.onnx.json"), b"{}").expect("writable");
        std::fs::write(voices.join("stays-medium.onnx"), b"weights").expect("writable");
        let model = places.model("tiny");
        std::fs::create_dir_all(&model).expect("writable");
        std::fs::write(model.join("model.bin"), b"weights").expect("writable");

        remove(&places, Kind::Voice, "gone-medium", &InUse::nothing()).expect("removed");
        assert!(!voices.join("gone-medium.onnx").exists());
        assert!(!voices.join("gone-medium.onnx.json").exists());
        assert!(
            voices.join("stays-medium.onnx").exists(),
            "a neighbour was removed"
        );

        remove(&places, Kind::Recogniser, "tiny", &InUse::nothing()).expect("removed");
        assert!(!model.exists());

        let nothing = InUse::nothing();
        assert!(remove(&places, Kind::Recogniser, "../settings.toml", &nothing).is_err());
        assert!(remove(&places, Kind::Voice, "", &nothing).is_err());
    }

    /// What the running session has loaded stays on disk, and the refusal
    /// says what to do about it. Everything else still goes.
    #[test]
    fn what_the_running_session_holds_is_not_removed() {
        let places = scratch("remove-in-use");
        let model = places.model("tiny");
        std::fs::create_dir_all(&model).expect("writable");
        std::fs::write(model.join("model.bin"), b"weights").expect("writable");
        let other = places.model("base");
        std::fs::create_dir_all(&other).expect("writable");

        let in_use =
            InUse::holding(Some("tiny".to_owned()), None, vec!["en_de".to_owned()]);
        let refused = remove(&places, Kind::Recogniser, "tiny", &in_use)
            .expect_err("the running session's model was removed from under it");
        assert!(refused.contains("stop it first"), "{refused}");
        assert!(model.exists());
        assert!(remove(&places, Kind::Translation, "en_de", &in_use).is_err());

        remove(&places, Kind::Recogniser, "base", &in_use).expect("not in use");
        assert!(!other.exists());
    }
}
