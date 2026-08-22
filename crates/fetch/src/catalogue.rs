//! What can be downloaded, and what each one costs.
//!
//! # Pinned, checksummed, and written down
//!
//! Every entry names an exact revision and carries a SHA-256 for each file,
//! taken from the copy that was downloaded and run. That is not paranoia about
//! the publisher — it is what makes "the model is installed" a claim rather
//! than a directory listing, and it is what [`crate::fetch`] needs to refuse a
//! truncated download instead of leaving one that fails much later.
//!
//! 0.7's `updater.py:331` skipped verification entirely when a `.sha256` was
//! absent, and ran the installer anyway.
//!
//! # Why the sizes are here
//!
//! Somebody choosing a model is choosing between "fast and wrong about German"
//! and "half a gigabyte". Making them find that out by watching a progress bar
//! is making them find it out too late.

use std::path::Path;

use voice2tts_core::plan::{Grade, Understands};

use crate::fetch::{self, FetchFault, Progress, Wanted};

/// One file that makes up a model.
#[derive(Debug)]
struct Piece {
    /// Its name, both upstream and on disk.
    name: &'static str,
    /// Its SHA-256, from the copy that was downloaded and run.
    sha256: &'static str,
}

/// A recognition model that can be fetched.
///
/// Private fields and no public constructor: the catalogue is the whole set,
/// and a caller inventing an entry would be inventing a checksum too.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Offered {
    key: &'static str,
    repository: &'static str,
    revision: &'static str,
    megabytes: u32,
    grade: Grade,
    understands: Understands,
    pieces: &'static [Piece],
}

impl Offered {
    /// The directory name it installs as, which is what the settings store.
    #[must_use]
    pub const fn key(&self) -> &'static str {
        self.key
    }

    /// Roughly how much has to be downloaded.
    #[must_use]
    pub const fn megabytes(&self) -> u32 {
        self.megabytes
    }

    /// How big it is, and therefore what it can be asked to do.
    #[must_use]
    pub const fn grade(&self) -> Grade {
        self.grade
    }

    /// Which languages it can hear.
    #[must_use]
    pub const fn understands(&self) -> Understands {
        self.understands
    }

    /// Fetch it into a models directory, if it is not already there.
    ///
    /// Every file is verified. Running this twice is free.
    ///
    /// # Errors
    ///
    /// [`FetchFault`] naming the URL or the path.
    pub fn fetch(&self, models: &Path) -> Result<std::path::PathBuf, FetchFault> {
        self.fetch_reporting(models, &|_piece, _progress| {})
    }

    /// [`Offered::fetch`], reporting how far each file has got.
    ///
    /// `report` gets the file's name and its progress — the model weights are
    /// the one that takes the time, and a person watching deserves to know
    /// which of the four files the number is about.
    ///
    /// # Errors
    ///
    /// As [`Offered::fetch`].
    pub fn fetch_reporting(
        &self,
        models: &Path,
        report: &dyn Fn(&str, Progress),
    ) -> Result<std::path::PathBuf, FetchFault> {
        let into = models.join(self.key);
        for piece in self.pieces {
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                self.repository, self.revision, piece.name
            );
            fetch::one_reporting(
                &Wanted::new(url, into.join(piece.name), piece.sha256),
                &|progress| report(piece.name, progress),
            )?;
        }
        tracing::info!(model = self.key, path = %into.display(), "model installed");
        Ok(into)
    }
}

/// The four files a converted `CTranslate2` Whisper model is made of.
macro_rules! whisper_files {
    ($config:literal, $model:literal) => {
        &[
            Piece {
                name: "config.json",
                sha256: $config,
            },
            Piece {
                name: "model.bin",
                sha256: $model,
            },
            // The tokenizer and vocabulary are identical across every Systran
            // Whisper conversion, which is worth knowing: a mismatch here means
            // the file changed, not that this model is different.
            Piece {
                name: "tokenizer.json",
                sha256: "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
            },
            Piece {
                name: "vocabulary.txt",
                sha256: "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
            },
        ]
    };
}

/// Every recognition model the app offers.
///
/// Multilingual only. The `.en` models are faster and cannot translate at all —
/// they have no task token in their vocabulary — and offering one to somebody
/// who then chooses "translate with the recogniser" is offering them a
/// combination that does not work. A `.en` model somebody supplies themselves
/// still runs; it is just not something we recommend into that trap.
pub const OFFERED: &[Offered] = &[
    Offered {
        key: "tiny",
        repository: "Systran/faster-whisper-tiny",
        // The head of `main` on 2026-08-22; unchanged since 2023-11-23.
        revision: "d90ca5fe260221311c53c58e660288d3deb8d356",
        megabytes: 75,
        grade: Grade::Tiny,
        understands: Understands::AnyLanguage,
        pieces: whisper_files!(
            "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8",
            "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"
        ),
    },
    Offered {
        key: "base",
        repository: "Systran/faster-whisper-base",
        // The head of `main` on 2026-08-22; unchanged since 2023-11-23.
        revision: "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        megabytes: 145,
        grade: Grade::Base,
        understands: Understands::AnyLanguage,
        pieces: whisper_files!(
            "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a",
            "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"
        ),
    },
    Offered {
        key: "small",
        repository: "Systran/faster-whisper-small",
        // The head of `main` on 2026-08-22; unchanged since 2023-11-23.
        revision: "536b0662742c02347bc0e980a01041f333bce120",
        megabytes: 484,
        grade: Grade::Small,
        understands: Understands::AnyLanguage,
        pieces: whisper_files!(
            "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
            "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"
        ),
    },
];

/// The model with this key, if it is one we offer.
#[must_use]
pub fn offered(key: &str) -> Option<&'static Offered> {
    OFFERED.iter().find(|one| one.key() == key)
}

/// Where the conversions are published, and whose.
///
/// Systran's account: the `faster-whisper` project's own `CTranslate2`
/// conversions, which is what [`OFFERED`] pins a handful of and what the
/// Models page lists all of.
const PUBLISHER: &str = "Systran";

/// One recognition model as the hub publishes it today.
///
/// Unlike [`Offered`], nothing here is pinned in this binary: the sizes and
/// the digest of the weights come from the hub's own listing at the moment
/// somebody asked. The weights are verified against that digest; the three
/// small files beside them are stored by the hub as git blobs, whose only
/// published digest is a SHA-1 of the git object, so they are proved by the
/// model loading — see [`crate::fetch::Checked::ByUsing`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Published {
    key: String,
    repository: String,
    megabytes: u32,
    pieces: Vec<PublishedPiece>,
}

/// One file of a published model.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PublishedPiece {
    name: String,
    /// The SHA-256 the hub publishes for large files, and nothing for small
    /// ones.
    sha256: Option<String>,
}

impl Published {
    /// The directory name it installs as, which is what the settings store.
    ///
    /// `small`, `large-v3`, `distil-large-v3`: the repository name with the
    /// publisher and the `faster-` prefix taken off.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Roughly how big the download is.
    #[must_use]
    pub const fn megabytes(&self) -> u32 {
        self.megabytes
    }

    /// Fetch it into a models directory, reporting each file's progress.
    ///
    /// # Errors
    ///
    /// [`FetchFault`] naming the URL or the path.
    pub fn fetch_reporting(
        &self,
        models: &Path,
        report: &dyn Fn(&str, Progress),
    ) -> Result<std::path::PathBuf, FetchFault> {
        let into = models.join(&self.key);
        for piece in &self.pieces {
            let url = format!(
                "https://huggingface.co/{}/resolve/main/{}",
                self.repository, piece.name
            );
            let wanted = match piece.sha256 {
                Some(ref sha256) => Wanted::new(url, into.join(&piece.name), sha256),
                None => Wanted::proved_by_use(
                    url,
                    into.join(&piece.name),
                    "a small file the hub stores as a git blob, proved by the model \
                     loading from it",
                ),
            };
            fetch::one_reporting(&wanted, &|progress| report(&piece.name, progress))?;
        }
        tracing::info!(model = %self.key, path = %into.display(), "model installed");
        Ok(into)
    }
}

/// Every recognition model the hub publishes, asked for right now.
///
/// Two requests per model — the listing, then each model's files for sizes
/// and the weights' digest. Only ever called from a button: this is the one
/// place the recognition list contacts a server, and the page says so.
///
/// # Errors
///
/// [`FetchFault::Network`] when the hub cannot be reached or answers with
/// something that is not its listing.
pub fn published() -> Result<Vec<Published>, FetchFault> {
    let listing_url = format!(
        "https://huggingface.co/api/models?author={PUBLISHER}&search=faster-whisper&limit=100"
    );
    let body = fetch::text(&listing_url)?;
    let listing: serde_json::Value =
        serde_json::from_str(&body).map_err(|why| FetchFault::Network {
            url: listing_url.clone(),
            why: format!("the hub's listing is not the JSON this build expects: {why}"),
        })?;
    let Some(entries) = listing.as_array() else {
        return Err(FetchFault::Network {
            url: listing_url,
            why: "the hub's listing is not a list".to_owned(),
        });
    };

    let mut found = Vec::new();
    for entry in entries {
        let Some(repository) = entry.get("id").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(key) = key_of(repository) else {
            continue;
        };
        found.push(describe(repository, key)?);
    }
    found.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(found)
}

/// `Systran/faster-whisper-small` → `small`; `Systran/faster-distil-whisper-large-v3`
/// → `distil-large-v3`. `None` for a repository that is not one of the
/// conversions.
fn key_of(repository: &str) -> Option<String> {
    let name = repository.strip_prefix(&format!("{PUBLISHER}/faster-"))?;
    if let Some(rest) = name.strip_prefix("whisper-") {
        return Some(rest.to_owned());
    }
    name.strip_prefix("distil-whisper-")
        .map(|rest| format!("distil-{rest}"))
}

/// Ask the hub which files a model has, how big, and what the weights hash to.
fn describe(repository: &str, key: String) -> Result<Published, FetchFault> {
    let url = format!("https://huggingface.co/api/models/{repository}?blobs=true");
    let body = fetch::text(&url)?;
    let detail: serde_json::Value =
        serde_json::from_str(&body).map_err(|why| FetchFault::Network {
            url: url.clone(),
            why: format!("the hub's answer is not the JSON this build expects: {why}"),
        })?;
    let mut pieces = Vec::new();
    let mut bytes = 0_u64;
    for file in detail
        .get("siblings")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(name) = file.get("rfilename").and_then(serde_json::Value::as_str) else {
            continue;
        };
        // The repository's own housekeeping, not the model.
        if name == "README.md" || name.starts_with('.') {
            continue;
        }
        bytes = bytes.saturating_add(
            file.get("size")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        );
        let sha256 = file
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        pieces.push(PublishedPiece {
            name: name.to_owned(),
            sha256,
        });
    }
    if pieces.is_empty() {
        return Err(FetchFault::Network {
            url,
            why: "the hub lists no files for this model".to_owned(),
        });
    }
    Ok(Published {
        key,
        repository: repository.to_owned(),
        megabytes: u32::try_from(bytes / 1_000_000).unwrap_or(u32::MAX),
        pieces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default model has to be one the app can fetch.
    ///
    /// The two live in different crates on purpose — `core` decides what the
    /// settings mean and may not look at what is downloadable — so nothing but
    /// a test can hold them together. Without this, a fresh install downloads
    /// everything except the one thing it is configured to use, and says
    /// nothing.
    #[test]
    fn the_default_model_is_one_we_offer() {
        let (settings, _advice) = voice2tts_core::settings::RawSettings::default().parse();
        assert!(
            offered(settings.model()).is_some(),
            "the settings default to {:?}, which is not in the catalogue",
            settings.model()
        );
    }

    /// A checksum is not optional, and neither is a non-empty one. An entry
    /// with a blank hash would verify nothing while looking as though it did.
    #[test]
    fn every_offered_file_carries_a_real_checksum() {
        for model in OFFERED {
            assert!(!model.pieces.is_empty(), "{} has no files", model.key());
            for piece in model.pieces {
                assert_eq!(
                    piece.sha256.len(),
                    64,
                    "{}/{} does not carry a SHA-256",
                    model.key(),
                    piece.name
                );
                assert!(
                    piece.sha256.chars().all(|c| c.is_ascii_hexdigit()),
                    "{}/{} is not hex",
                    model.key(),
                    piece.name
                );
            }
        }
    }

    /// Every offered model has to be able to translate, or offering it beside
    /// the "translate with the recogniser" setting is offering a trap.
    #[test]
    fn nothing_offered_is_english_only() {
        for model in OFFERED {
            assert_eq!(
                model.understands(),
                Understands::AnyLanguage,
                "{} cannot translate and should not be offered",
                model.key()
            );
        }
    }

    /// The grade in the catalogue has to match what the plan works out from the
    /// name, or the settings window and the plan would disagree about whether a
    /// model is good enough to translate.
    #[test]
    fn the_catalogue_and_the_plan_agree_about_size() {
        for model in OFFERED {
            let from_name = voice2tts_core::plan::Recogniser::from_name(model.key());
            assert_eq!(
                from_name.grade(),
                model.grade(),
                "{} is graded two different ways",
                model.key()
            );
            assert_eq!(
                from_name.understands(),
                model.understands(),
                "{}",
                model.key()
            );
        }
    }

    #[test]
    fn a_key_nobody_offers_is_not_found() {
        assert!(offered("small").is_some());
        assert!(offered("gigantic").is_none());
    }

    /// Somebody choosing a model is choosing between "fast and wrong about
    /// German" and "half a gigabyte". The size has to be there to choose with.
    #[test]
    fn sizes_are_in_the_catalogue_rather_than_a_surprise() {
        for model in OFFERED {
            assert!(model.megabytes() > 0, "{}", model.key());
        }
        let sizes: Vec<u32> = OFFERED.iter().map(Offered::megabytes).collect();
        assert!(sizes.windows(2).all(|pair| pair[0] < pair[1]), "{sizes:?}");
    }

    /// The repository name becomes the directory name the settings store,
    /// with the publisher and the `faster-` spelled out of it.
    #[test]
    fn a_repository_becomes_the_key_the_settings_use() {
        assert_eq!(
            key_of("Systran/faster-whisper-small").as_deref(),
            Some("small")
        );
        assert_eq!(
            key_of("Systran/faster-whisper-large-v3").as_deref(),
            Some("large-v3")
        );
        assert_eq!(
            key_of("Systran/faster-distil-whisper-large-v3").as_deref(),
            Some("distil-large-v3")
        );
        assert_eq!(key_of("Systran/something-else"), None);
        assert_eq!(key_of("Somebody/faster-whisper-small"), None);
    }
}
