//! Translating with downloaded OPUS-MT models.
//!
//! The other of the two ways this app translates. The recogniser's own
//! `<|translate|>` task is free and only ever produces English; a chain of
//! Marian models goes anywhere a pair exists, at the cost of a download and a
//! second forward pass.
//!
//! Which one is used is [`voice2tts_core::settings::Translation`]'s job, and
//! the two cannot both be on: that is the illegal state 0.7 could write down
//! and this one cannot.
//!
//! # The layout, and the M0 finding
//!
//! 0.7 published each pair as a zip laid out
//!
//! ```text
//! model/config.json
//! model/model.bin
//! model/shared_vocabulary.json
//! source.spm
//! target.spm
//! ```
//!
//! and `ct2rs::Translator::new` wants all five in one directory. Found in M0
//! and recorded there as "a publishing-side fix"; it is fixed here instead,
//! at install time, because the zips that exist are the ones users already
//! have and republishing sixteen of them to move a directory is not a fix, it
//! is a migration.
//!
//! # A chain is not a translator
//!
//! Two hops means two models and two forward passes, and the middle language is
//! real text that the second model reads. [`Chain`] holds them in order, so
//! "translate" is one call whether it is one hop or two — and the *plan* has
//! already said which it will be, so the interface is not finding out here.

use std::fs;
use std::path::{Path, PathBuf};

use ct2rs::{Config, TranslationOptions, Translator};
use voice2tts_core::language::Language;
use voice2tts_core::plan::{Hop, Route};
use voice2tts_core::sentences;
use voice2tts_core::units::Threads;

use crate::runtime::Device;
use voice2tts_fetch::fetch::{self, FetchFault, Progress, Wanted};

/// Where the pairs are published.
///
/// The project's own release assets. The manifest beside them carries a
/// checksum for each, which is what [`voice2tts_fetch::fetch`] verifies — so trusting
/// this URL is trusting the project, and nothing else.
const MANIFEST: &str =
    "https://github.com/aldenparker/Voice2TTS/releases/download/models-2/manifest.json";

/// Where one pair's archive lives, given its asset name.
const ASSET: &str = "https://github.com/aldenparker/Voice2TTS/releases/download/models-2/";

/// Why translation is not available.
#[derive(Debug, thiserror::Error)]
pub enum TranslateFault {
    /// A pair would not load.
    #[error("the {pair} translation model will not load: {why}")]
    WillNotLoad {
        /// Which pair, as `en_de`.
        pair: String,
        /// What `CTranslate2` said.
        why: String,
    },
    /// A pair the route needs is not installed.
    #[error("the {pair} translation model is not installed")]
    NotInstalled {
        /// Which pair, as `en_de`.
        pair: String,
    },
    /// The model ran and failed.
    #[error("translating {pair} failed: {why}")]
    Failed {
        /// Which pair.
        pair: String,
        /// What `CTranslate2` said.
        why: String,
    },
    /// A pair produced nothing.
    ///
    /// A fault rather than an empty string. 0.7's `pipeline.py:965` spoke the
    /// *source* text when this happened, with no message — so a user heard
    /// their own words in the wrong language and had no way to know why.
    #[error("the {pair} model translated {text:?} into nothing")]
    Nothing {
        /// Which pair.
        pair: String,
        /// What went in.
        text: String,
    },
    /// Something could not be downloaded.
    #[error(transparent)]
    Fetch(#[from] FetchFault),
}

/// One installed pair, on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Installed {
    hop: Hop,
    at: PathBuf,
}

impl Installed {
    /// Which languages, and in which direction.
    #[must_use]
    pub const fn hop(&self) -> Hop {
        self.hop
    }

    /// Where its files are.
    #[must_use]
    pub fn at(&self) -> &Path {
        &self.at
    }
}

/// Every translation pair that is present.
///
/// Scanning looks for a **loadable** layout rather than a directory with the
/// right name: a half-extracted pair has the name and none of the files, and
/// 0.7's `is_usable` checked for `model.bin` alone and called that installed.
#[must_use]
pub fn installed(root: &Path) -> Vec<Installed> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let at = entry.path();
        if !at.is_dir() {
            continue;
        }
        let Some(name) = at.file_name().and_then(std::ffi::OsStr::to_str) else {
            continue;
        };
        let Some(hop) = hop_from(name) else {
            continue;
        };
        if !is_loadable(&at) {
            tracing::warn!(pair = name, path = %at.display(), "an incomplete translation pair");
            continue;
        }
        found.push(Installed { hop, at });
    }
    found.sort_by_key(|one| one.at.clone());
    found
}

/// Every hop that is installed, for [`voice2tts_core::plan::route`].
#[must_use]
pub fn hops(root: &Path) -> Vec<Hop> {
    installed(root).into_iter().map(|one| one.hop).collect()
}

/// `en_de` as a hop, or `None` when the name is not a pair.
fn hop_from(name: &str) -> Option<Hop> {
    let (from, to) = name.split_once('_')?;
    let source = Language::parse(from).ok()?;
    let target = Language::parse(to).ok()?;
    Some(Hop::new(source, target))
}

/// Whether a directory holds everything `ct2rs::Translator` needs.
///
/// All of it, not one file of it. The tokenizer is as necessary as the weights,
/// and a pair missing one loads far enough to fail on the first sentence.
fn is_loadable(at: &Path) -> bool {
    at.join("model.bin").is_file()
        && at.join("config.json").is_file()
        && (at.join("shared_vocabulary.json").is_file()
            || at.join("shared_vocabulary.txt").is_file())
        && at.join("source.spm").is_file()
        && at.join("target.spm").is_file()
}

/// A loaded chain of one or two models.
///
/// Holding one means every hop's weights and tokenizers parsed. Not `Clone`:
/// `CTranslate2` models are large and a chain belongs to one stage thread.
pub struct Chain {
    hops: Vec<(Hop, Translator<ct2rs::tokenizers::auto::Tokenizer>)>,
}

impl std::fmt::Debug for Chain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let route: Vec<String> = self.hops.iter().map(|(hop, _)| hop.to_string()).collect();
        f.debug_struct("Chain")
            .field("route", &route.join(" via "))
            .finish()
    }
}

impl Chain {
    /// Load every model a route needs.
    ///
    /// # Errors
    ///
    /// [`TranslateFault::NotInstalled`] when a hop is missing — which the plan
    /// should already have said, so reaching this means the disk changed under
    /// the app — or [`TranslateFault::WillNotLoad`] when one refuses.
    pub fn load(
        route: &Route,
        root: &Path,
        device: Device,
        threads: Threads,
    ) -> Result<Self, TranslateFault> {
        // The same number the recogniser runs on, and for the same reason: a
        // hop left on CTranslate2's default of four threads is a hop that takes
        // several times as long as it needs to, with nothing reporting it. See
        // `crate::threads`.
        let running_on = crate::threads::resolve(threads);
        let mut loaded = Vec::with_capacity(route.hops().len());
        for hop in route.hops() {
            let name = hop.to_string();
            let at = root.join(&name);
            if !is_loadable(&at) {
                return Err(TranslateFault::NotInstalled { pair: name });
            }
            // A foreign struct literal; `ct2rs::Config` has no constructor.
            let config = Config {
                device: device.to_backend(),
                num_threads_per_replica: running_on.get(),
                ..Config::default()
            };
            let model = Translator::new(&at, &config).map_err(|why| {
                TranslateFault::WillNotLoad {
                    pair: name.clone(),
                    why: why.to_string(),
                }
            })?;
            tracing::info!(
                pair = %name,
                ?device,
                threads = running_on.get(),
                "translation model loaded"
            );
            loaded.push((*hop, model));
        }
        Ok(Self { hops: loaded })
    }

    /// The route this chain follows.
    #[must_use]
    pub fn route(&self) -> Vec<Hop> {
        self.hops.iter().map(|(hop, _)| *hop).collect()
    }

    /// Translate one piece of text, through every hop in order.
    ///
    /// # Errors
    ///
    /// [`TranslateFault`] naming the hop that failed. An empty result is a
    /// fault rather than an empty string: 0.7 spoke the source text when this
    /// happened, so a user heard their own words in the wrong language with no
    /// explanation.
    pub fn translate(&self, text: &str) -> Result<String, TranslateFault> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        let mut carrying = trimmed.to_owned();
        for (hop, model) in &self.hops {
            let name = hop.to_string();
            // One sentence at a time. Marian models are sentence-level: handed
            // two, they translate the first and stop, and the result is a
            // fluent sentence missing half of what somebody said. Nothing
            // reports it, because from the model's side nothing went wrong.
            //
            // Found by running it: "Hello, can you hear me? This is a test of
            // the translation." came back as "Hallo, können Sie mich hören?"
            // and the rest was simply gone.
            let pieces = sentences::split(&carrying);
            let out = model
                .translate_batch(&pieces, &TranslationOptions::default(), None)
                .map_err(|why| TranslateFault::Failed {
                    pair: name.clone(),
                    why: why.to_string(),
                })?;

            let translated: Vec<String> = out
                .into_iter()
                .map(|(said, _score)| said.trim().to_owned())
                .filter(|said| !said.is_empty())
                .collect();
            if translated.len() != pieces.len() {
                // Some sentence came back empty. A fault rather than a shorter
                // paragraph: 0.7 spoke the SOURCE text when this happened, so a
                // user heard their own words in the wrong language with no
                // explanation at all.
                return Err(TranslateFault::Nothing {
                    pair: name,
                    text: carrying,
                });
            }

            let joined = translated.join(" ");
            tracing::debug!(pair = %name, from = %carrying, to = %joined, "translated");
            carrying = joined;
        }
        Ok(carrying)
    }
}

/// One pair that can be downloaded, as the published manifest describes it.
#[derive(Debug, Clone, serde::Deserialize)]
#[non_exhaustive]
pub struct Available {
    /// Two-letter source code.
    pub source: String,
    /// Two-letter target code.
    pub target: String,
    /// The asset's file name.
    pub asset: String,
    /// How big the download is.
    #[serde(default)]
    pub bytes: u64,
    /// Its SHA-256.
    pub sha256: String,
    /// Where the model came from, for the About box and the licence.
    #[serde(default)]
    pub origin: String,
    /// Which licence it is under.
    #[serde(default)]
    pub licence: String,
}

/// The published manifest.
#[derive(Debug, serde::Deserialize)]
struct Manifest {
    pairs: Vec<Available>,
}

/// Ask what pairs are published.
///
/// # Errors
///
/// [`FetchFault::Network`] when the manifest cannot be fetched or read.
pub fn published() -> Result<Vec<Available>, FetchFault> {
    // Through `fetch::text` like every other request the app makes -- this
    // was the one place that called the HTTP library directly, which meant
    // one place with its own timeout and its own error wording.
    let body = fetch::text(MANIFEST)?;
    let manifest: Manifest =
        serde_json::from_str(&body).map_err(|why| FetchFault::Network {
            url: MANIFEST.to_owned(),
            why: format!("the manifest is not the JSON this build expects: {why}"),
        })?;
    Ok(manifest.pairs)
}

/// Fetch one published pair and install it.
///
/// # Errors
///
/// [`TranslateFault::Fetch`] when the download fails or arrives with the wrong
/// checksum.
pub fn install(pair: &Available, root: &Path) -> Result<PathBuf, TranslateFault> {
    install_reporting(pair, root, &|_progress| {})
}

/// [`install`], reporting how far the archive has got.
///
/// # Errors
///
/// As [`install`].
pub fn install_reporting(
    pair: &Available,
    root: &Path,
    report: &dyn Fn(Progress),
) -> Result<PathBuf, TranslateFault> {
    let name = format!("{}_{}", pair.source, pair.target);
    let into = root.join(&name);
    if is_loadable(&into) {
        tracing::debug!(pair = %name, "already installed");
        return Ok(into);
    }

    let archive = root.join(&pair.asset);
    let url = format!("{ASSET}{}", pair.asset);
    fetch::one_reporting(&Wanted::new(url, archive.clone(), &pair.sha256), report)?;

    // Extract flat. `Translator::new` wants the weights and the tokenizers in
    // one directory, and the published zips put the weights one level down --
    // the M0 finding, fixed here at install time rather than by republishing
    // sixteen archives.
    for wanted in [
        "config.json",
        "model.bin",
        "shared_vocabulary.json",
        "source.spm",
        "target.spm",
        "LICENSE",
    ] {
        // `LICENSE` is not required; a pair without one still works and the
        // About box simply has less to show.
        let taken = fetch::from_zip(&archive, wanted, &into.join(wanted));
        if let Err(why) = taken {
            if wanted == "LICENSE" {
                tracing::debug!(pair = %name, "no licence file in the archive");
            } else {
                return Err(TranslateFault::Fetch(why));
            }
        }
    }

    let _ignored = fs::remove_file(&archive);
    if !is_loadable(&into) {
        return Err(TranslateFault::NotInstalled { pair: name });
    }
    tracing::info!(pair = %name, path = %into.display(), "translation pair installed");
    Ok(into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_name_is_a_pair_of_languages() {
        assert_eq!(
            hop_from("en_de"),
            Some(Hop::new(Language::English, Language::German))
        );
        assert_eq!(
            hop_from("ja_en"),
            Some(Hop::new(Language::Japanese, Language::English))
        );
        assert_eq!(hop_from("notapair"), None, "no underscore");
        assert_eq!(hop_from("xx_yy"), None, "not languages we know");
    }

    /// The 0.7 bug. `is_usable` checked for `model.bin` and called that
    /// installed, so a half-extracted pair loaded far enough to fail on the
    /// first sentence.
    #[test]
    fn a_pair_missing_its_tokenizer_is_not_installed() {
        let dir = std::env::temp_dir()
            .join("voice2tts-tests")
            .join("half-a-pair")
            .join("en_de");
        let _ignored = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("a temporary directory");
        for file in ["model.bin", "config.json", "shared_vocabulary.json"] {
            fs::write(dir.join(file), b"not really").expect("writable");
        }
        assert!(
            !is_loadable(&dir),
            "the weights alone are not a translation model"
        );

        for file in ["source.spm", "target.spm"] {
            fs::write(dir.join(file), b"not really").expect("writable");
        }
        assert!(is_loadable(&dir), "now it has everything");

        // ...and the scan reports it rather than listing the broken one.
        let found = installed(dir.parent().unwrap_or(&dir));
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].hop(),
            Hop::new(Language::English, Language::German)
        );
    }

    /// An empty translation is a fault, not an empty string. 0.7 spoke the
    /// source text when this happened, with no message, so a user heard their
    /// own words in the wrong language and had no way to know why.
    #[test]
    fn an_empty_translation_reads_as_the_problem_it_is() {
        let fault = TranslateFault::Nothing {
            pair: "en_de".to_owned(),
            text: "hello there".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("en_de"), "{said}");
        assert!(said.contains("nothing"), "{said}");
    }

    #[test]
    fn every_fault_names_the_pair() {
        let faults = [
            TranslateFault::WillNotLoad {
                pair: "en_de".to_owned(),
                why: "not a model".to_owned(),
            },
            TranslateFault::NotInstalled {
                pair: "en_de".to_owned(),
            },
            TranslateFault::Failed {
                pair: "en_de".to_owned(),
                why: "out of memory".to_owned(),
            },
        ];
        for fault in faults {
            assert!(fault.to_string().contains("en_de"), "{fault}");
        }
    }

    #[test]
    fn a_directory_that_is_not_there_is_no_pairs_rather_than_a_crash() {
        let nowhere = std::env::temp_dir()
            .join("voice2tts-tests")
            .join("no-pairs-here");
        let _ignored = fs::remove_dir_all(&nowhere);
        assert!(installed(&nowhere).is_empty());
        assert!(hops(&nowhere).is_empty());
    }
}
