//! What can be downloaded, what already is, and fetching one thing.
//!
//! # Why this is in the engine, not the window
//!
//! The Models page shows three lists — recognition models, voices,
//! translation pairs — and a Fetch button on each row. *Which* rows, what
//! each one says, whether it counts as installed, and what fetching it means
//! are policy, the same whichever interface asks; the CLI's `models`,
//! `voices` and `pairs` commands answer the same questions. So the lists are
//! built here, from the acquisition tables in `voice2tts-fetch` and what is
//! on disk, and the window renders rows.
//!
//! # Nothing contacts a server on its own
//!
//! The recognition-model and voice lists are tables compiled into the app:
//! showing them costs no request. The translation pairs are *published* — a
//! manifest on the release page — and listing them means asking for it. That
//! ask happens only when a person presses the button for it, and the list
//! says so until they do. Fetching anything is likewise a press.
//!
//! # Installed means what it says, as far as it can be said cheaply
//!
//! A voice is installed when it is in the proved catalogue — loaded, not
//! merely present. A translation pair is installed when its directory has a
//! loadable layout. A recognition model is installed when every file the
//! catalogue names for it is there: proving one means loading a Whisper
//! model, which is seconds per row, so presence-of-every-piece is the honest
//! limit of a page that redraws.

use std::fmt;
use std::path::Path;

use voice2tts_core::language::Language;
use voice2tts_core::plan::{Grade, Recogniser};
use voice2tts_fetch::catalogue;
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

/// One thing that can be fetched, and whether it already has been.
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
    /// Which list it belongs in.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// What to ask [`fetch`] for: the model or voice key, or `en_de`.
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

    /// Roughly how big the download is. Zero when the source did not say.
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

/// What is already on disk, as the inventory needs to know it.
///
/// Built by [`Have::look`] rather than discovered inside [`inventory`], so the
/// inventory is a pure function of its inputs and the tests can say "these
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

/// Every row the page shows, recognition models first, then voices, then
/// translation pairs.
///
/// `published` is `None` until somebody has asked for the manifest, in which
/// case the translation section is empty and the interface says why. Pure:
/// two tables, one answer, nothing read.
#[must_use]
pub fn inventory(have: &Have, published: Option<&[Available]>) -> Vec<Row> {
    let mut rows = Vec::new();

    for offered in catalogue::OFFERED {
        let key = offered.key().to_owned();
        rows.push(Row {
            kind: Kind::Recogniser,
            installed: have.models.contains(&key),
            label: key.clone(),
            detail: describe_grade(offered.grade()),
            megabytes: offered.megabytes(),
            key,
        });
    }

    for offered in library::OFFERED {
        let key = offered.key().to_owned();
        rows.push(Row {
            kind: Kind::Voice,
            installed: have.voices.contains(&key),
            label: key.clone(),
            detail: offered.speaks().name().to_owned(),
            megabytes: offered.megabytes(),
            key,
        });
    }

    if let Some(pairs) = published {
        for pair in pairs {
            let key = format!("{}_{}", pair.source, pair.target);
            rows.push(Row {
                kind: Kind::Translation,
                installed: have.pairs.contains(&key),
                label: pair_label(pair),
                detail: pair_detail(pair),
                megabytes: u32::try_from(pair.bytes / 1_000_000).unwrap_or(u32::MAX),
                key,
            });
        }
    }

    rows
}

/// What a grade is good for, in one line.
fn describe_grade(grade: Grade) -> String {
    let speed = match grade {
        Grade::Tiny => "fastest, hears worst",
        Grade::Base => "quick",
        Grade::Small => "the first size that translates usefully",
        Grade::Medium => "better again, about three times the cost of small",
        Grade::Large => "the best available, and the slowest",
        Grade::Unknown => "a model this build does not know",
    };
    if grade.translates_well() {
        speed.to_owned()
    } else {
        format!("{speed}; too small to translate well")
    }
}

/// `English → German`, or the codes when a language is not one this build
/// names.
fn pair_label(pair: &Available) -> String {
    let name = |code: &str| {
        Language::parse(code).map_or_else(|_| code.to_owned(), |one| one.name().to_owned())
    };
    format!("{} → {}", name(&pair.source), name(&pair.target))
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
/// `published` is the manifest the translation rows came from, passed back
/// so a pair can be found by its key without asking the server again.
pub fn fetch<S: Fn(Step)>(
    places: &Places,
    runtime: Onnx,
    kind: Kind,
    key: &str,
    published: &[Available],
    say: &S,
) {
    match kind {
        Kind::Recogniser => fetch_model(places, key, say),
        Kind::Voice => fetch_voice(places, runtime, key, say),
        Kind::Translation => fetch_pair(places, key, published, say),
    }
}

fn fetch_model<S: Fn(Step)>(places: &Places, key: &str, say: &S) {
    let Some(offered) = catalogue::offered(key) else {
        say(Step::Stopped(format!(
            "{key:?} is not a recognition model this build offers"
        )));
        return;
    };
    let what = format!("the {} recognition model", offered.key());
    say(Step::Fetching(format!(
        "{what}, about {} MB",
        offered.megabytes()
    )));
    let fetched = offered.fetch_reporting(&places.models(), &|piece, progress| {
        say(Step::Progress {
            what: format!("{what} ({piece})"),
            done: progress.done(),
            total: progress.total(),
        });
    });
    if let Err(why) = fetched {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Proved the way the plan proves it: the directory's name says what it
    // is, and every piece the catalogue names is there. Loading it would be
    // the stronger claim, and the first session to use it makes that claim
    // loudly if it is false.
    if !complete(&places.model(key)) {
        say(Step::Stopped(format!(
            "{key} downloaded and a file is still missing from {}",
            places.model(key).display()
        )));
        return;
    }
    let _recognised = Recogniser::from_name(key);
    say(Step::Ready {
        fetched_voice: None,
    });
}

/// Whether a model directory holds everything the catalogue says it should.
fn complete(at: &Path) -> bool {
    [
        "config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.txt",
    ]
    .iter()
    .all(|piece| at.join(piece).is_file())
}

fn fetch_voice<S: Fn(Step)>(places: &Places, runtime: Onnx, key: &str, say: &S) {
    let Some(voice) = library::offered(key) else {
        say(Step::Stopped(format!(
            "{key:?} is not a voice this build offers"
        )));
        return;
    };
    let what = format!("the {} voice", voice.key());
    say(Step::Fetching(format!(
        "{what}, about {} MB",
        voice.megabytes()
    )));
    let voices = places.voices();
    let fetched = voice.fetch_reporting(&voices, &|progress| {
        say(Step::Progress {
            what: what.clone(),
            done: progress.done(),
            total: progress.total(),
        });
    });
    if let Err(why) = fetched {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Proved by loading, which is what verifies the config -- see
    // `voice2tts_models::library`.
    let (catalogue, _advice) = voice2tts_models::voices::Catalogue::scan(&voices);
    let Some(installed) = catalogue.find(voice.key()) else {
        say(Step::Stopped(format!(
            "{} downloaded and then would not scan",
            voice.key()
        )));
        return;
    };
    if let Err(why) = voice2tts_models::synth::Synthesiser::load(installed, runtime) {
        say(Step::Stopped(why.to_string()));
        return;
    }
    say(Step::Ready {
        fetched_voice: Some(voice.key().to_owned()),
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

    /// Every offered model and voice is a row, in table order, and only the
    /// ones on disk say installed.
    #[test]
    fn the_tables_become_rows_and_installed_means_on_disk() {
        let have = Have::exactly(
            vec!["en_US-hfc_male-medium".to_owned()],
            vec!["base".to_owned()],
            Vec::new(),
        );
        let rows = inventory(&have, None);

        let models: Vec<&Row> = rows
            .iter()
            .filter(|row| row.kind() == Kind::Recogniser)
            .collect();
        assert_eq!(models.len(), catalogue::OFFERED.len());
        let base = models
            .iter()
            .find(|row| row.key() == "base")
            .expect("base is offered");
        assert!(base.is_installed());
        assert!(
            models.iter().filter(|row| row.is_installed()).count() == 1,
            "only base is on disk"
        );

        let voices: Vec<&Row> = rows
            .iter()
            .filter(|row| row.kind() == Kind::Voice)
            .collect();
        assert_eq!(voices.len(), library::OFFERED.len());
        let hfc = voices
            .iter()
            .find(|row| row.key() == "en_US-hfc_male-medium")
            .expect("offered");
        assert!(hfc.is_installed());
        assert_eq!(hfc.detail(), "English");

        // Nobody has asked for the manifest: no translation rows, no request.
        assert!(rows.iter().all(|row| row.kind() != Kind::Translation));
    }

    /// The translation section appears only once the manifest was asked for,
    /// names languages for people, and knows which pairs are installed.
    #[test]
    fn published_pairs_become_rows_with_spoken_names() {
        let have = Have::exactly(Vec::new(), Vec::new(), vec!["en_de".to_owned()]);
        let published = [pair("en", "de"), pair("en", "ja")];
        let rows = inventory(&have, Some(&published));
        let pairs: Vec<&Row> = rows
            .iter()
            .filter(|row| row.kind() == Kind::Translation)
            .collect();
        assert_eq!(pairs.len(), 2);
        assert_eq!(
            pairs.first().map(|row| row.label()),
            Some("English → German")
        );
        assert!(pairs.first().is_some_and(|row| row.is_installed()));
        assert!(pairs.get(1).is_some_and(|row| !row.is_installed()));
        assert_eq!(pairs.first().map(|row| row.megabytes()), Some(300));
        assert!(
            pairs
                .first()
                .is_some_and(|row| row.detail().contains("Helsinki-NLP")),
            "the origin is worth showing"
        );
    }

    /// The grade line says the one thing that matters about size: whether
    /// it can be trusted to translate.
    #[test]
    fn small_models_say_they_cannot_translate() {
        assert!(describe_grade(Grade::Base).contains("too small to translate"));
        assert!(!describe_grade(Grade::Small).contains("too small"));
    }

    /// A fetch for something nobody offers stops and says so, rather than
    /// reporting Ready for nothing.
    #[test]
    fn fetching_an_unknown_key_stops_with_its_name() {
        let dir = std::env::temp_dir()
            .join("voice2tts-tests")
            .join("downloads-unknown");
        let _ignored = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        let places = Places::at(dir).expect("a writable root");

        let said = std::cell::RefCell::new(Vec::new());
        fetch_model(&places, "no-such-model", &|step| {
            said.borrow_mut().push(step);
        });
        let said = said.into_inner();
        assert!(
            matches!(said.as_slice(), [Step::Stopped(why)] if why.contains("no-such-model")),
            "{said:?}"
        );

        let said = std::cell::RefCell::new(Vec::new());
        fetch_pair(&places, "xx_yy", &[], &|step| said.borrow_mut().push(step));
        assert!(
            matches!(said.into_inner().as_slice(), [Step::Stopped(_)]),
            "an unpublished pair should stop"
        );
    }
}
