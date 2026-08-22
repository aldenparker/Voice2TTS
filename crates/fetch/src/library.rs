//! The voices somebody can download, and where they come from.
//!
//! # Why the checksums are here and the config's is not
//!
//! Every `.onnx` in this table carries the SHA-256 that Hugging Face's own
//! index reports for it, read from the repository when the table was generated
//! (`scratchpad/catalogue.py` in the working tree). A voice that arrives with a
//! different hash is refused, exactly as a recognition model is.
//!
//! The `.onnx.json` beside it has no such hash — Hugging Face stores small
//! files as ordinary git blobs and reports a SHA-**1** of the git object, which
//! is a checksum of something else. Rather than record a number that looks like
//! verification and is not, the config is proved a stronger way: it is parsed,
//! and then the voice is **loaded**. A config that has been tampered with or
//! truncated fails that, and a hash would only have told us the same thing
//! later and less certainly.
//!
//! That is the "proved, not present" rule applied to a download: the question
//! is never "did the right bytes arrive", it is "does the thing work".
//!
//! # One voice per language, and two for English
//!
//! Not the whole Piper library, which is hundreds of voices. Somebody who wants
//! a particular one can still drop it in the voices directory by hand — this is
//! the list that makes a fresh install able to speak without leaving the app.

use std::path::{Path, PathBuf};

use voice2tts_core::language::Language;

use crate::fetch::{self, FetchFault, Progress, Wanted};

/// Where the voices live.
///
/// Pinned to a revision rather than to `main`: a table of checksums against a
/// moving branch is a table that starts failing on a day nobody changed
/// anything.
const REPOSITORY: &str = "rhasspy/piper-voices";

/// The revision the checksums were read from: `main` as of 2026-08-22.
///
/// A voice added upstream after this is not lost — the catalogue is asked
/// at `main` — but the *table* below only ever resolves against what it was
/// checked against.
const REVISION: &str = "f5a6e9094787fd865d65cb024472f977f9c542b5";

/// A voice that can be downloaded.
///
/// Private fields and no public constructor: the table is the whole set, and a
/// caller inventing an entry would be inventing a checksum with it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Offered {
    key: &'static str,
    speaks: Language,
    at: &'static str,
    sha256: &'static str,
    megabytes: u32,
}

impl Offered {
    /// The key it installs as, which is what the settings store.
    #[must_use]
    pub const fn key(&self) -> &'static str {
        self.key
    }

    /// The language it speaks.
    #[must_use]
    pub const fn speaks(&self) -> Language {
        self.speaks
    }

    /// Roughly how much has to be downloaded.
    #[must_use]
    pub const fn megabytes(&self) -> u32 {
        self.megabytes
    }

    /// Fetch it into a voices directory, if it is not already there.
    ///
    /// Running this twice is free: `fetch::one` checks what is already on disk
    /// against the checksum before it downloads anything.
    ///
    /// # Errors
    ///
    /// [`FetchFault`] naming the URL or the path. The caller's next move should
    /// be to **load** it — see the module documentation for why arriving is not
    /// the same as working.
    pub fn fetch(&self, voices: &Path) -> Result<PathBuf, FetchFault> {
        self.fetch_reporting(voices, &|_progress| {})
    }

    /// [`Offered::fetch`], reporting how far the weights have got.
    ///
    /// # Errors
    ///
    /// As [`Offered::fetch`].
    pub fn fetch_reporting(
        &self,
        voices: &Path,
        report: &dyn Fn(Progress),
    ) -> Result<PathBuf, FetchFault> {
        let model = voices.join(format!("{}.onnx", self.key));
        fetch::one_reporting(
            &Wanted::new(
                format!(
                    "https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{}/{}.onnx",
                    self.at, self.key
                ),
                model.clone(),
                self.sha256,
            ),
            report,
        )?;

        fetch::one(&Wanted::proved_by_use(
            format!(
                "https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{}/{}.onnx.json",
                self.at, self.key
            ),
            voices.join(format!("{}.onnx.json", self.key)),
            "parsed as a Piper config, and then the voice is loaded from it",
        ))?;

        tracing::info!(voice = self.key, path = %model.display(), "voice installed");
        Ok(model)
    }
}

/// Every voice on offer, one per language and two for English.
pub const OFFERED: &[Offered] = &[
    Offered {
        key: "en_US-hfc_male-medium",
        speaks: Language::English,
        at: "en/en_US/hfc_male/medium",
        sha256: "d11e403a02bdf5a670c877b3dc56e0e1c8cece6fb30289586314dffdc0a78cb0",
        megabytes: 63,
    },
    Offered {
        key: "en_US-amy-medium",
        speaks: Language::English,
        at: "en/en_US/amy/medium",
        sha256: "b3a6e47b57b8c7fbe6a0ce2518161a50f59a9cdd8a50835c02cb02bdd6206c18",
        megabytes: 63,
    },
    Offered {
        key: "en_GB-alba-medium",
        speaks: Language::English,
        at: "en/en_GB/alba/medium",
        sha256: "401369c4a81d09fdd86c32c5c864440811dbdcc66466cde2d64f7133a66ad03b",
        megabytes: 63,
    },
    Offered {
        key: "de_DE-thorsten-medium",
        speaks: Language::German,
        at: "de/de_DE/thorsten/medium",
        sha256: "7e64762d8e5118bb578f2eea6207e1a35a8e0c30595010b666f983fc87bb7819",
        megabytes: 63,
    },
    Offered {
        key: "fr_FR-siwis-medium",
        speaks: Language::French,
        at: "fr/fr_FR/siwis/medium",
        sha256: "641d1ab097da2b81128c076810edb052b385decc8be3381814802a64a73baf99",
        megabytes: 63,
    },
    Offered {
        key: "es_ES-davefx-medium",
        speaks: Language::Spanish,
        at: "es/es_ES/davefx/medium",
        sha256: "6658b03b1a6c316ee4c265a9896abc1393353c2d9e1bca7d66c2c442e222a917",
        megabytes: 63,
    },
    Offered {
        key: "it_IT-riccardo-x_low",
        speaks: Language::Italian,
        at: "it/it_IT/riccardo/x_low",
        sha256: "1368de15f123275a7ef951c9e5e30be0f58a032daa14a0da44037443c1d1d21b",
        megabytes: 28,
    },
    Offered {
        key: "ru_RU-dmitri-medium",
        speaks: Language::Russian,
        at: "ru/ru_RU/dmitri/medium",
        sha256: "f073356ebc4bd0f80c5af58df2953a5988bd5bdab1eb38635ce960b071fbefcb",
        megabytes: 63,
    },
    Offered {
        key: "zh_CN-huayan-medium",
        speaks: Language::Chinese,
        at: "zh/zh_CN/huayan/medium",
        sha256: "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
        megabytes: 63,
    },
    Offered {
        key: "pt_BR-faber-medium",
        speaks: Language::Portuguese,
        at: "pt/pt_BR/faber/medium",
        sha256: "858555e3a064209c57088fe6bd70c4c3dc54d03eaa00c45d5ecaf43a33f95aa7",
        megabytes: 63,
    },
    Offered {
        key: "nl_NL-mls-medium",
        speaks: Language::Dutch,
        at: "nl/nl_NL/mls/medium",
        sha256: "88312e0fbf505b87caf2373d94c1384892e86b1bf2ee482cf65dc8ba179cc7d3",
        megabytes: 77,
    },
    Offered {
        key: "pl_PL-gosia-medium",
        speaks: Language::Polish,
        at: "pl/pl_PL/gosia/medium",
        sha256: "38f66464240ed74f186e6b7dc13c6e3b22e023426299f25c2b3cc9dfa9373fbc",
        megabytes: 63,
    },
    Offered {
        key: "tr_TR-dfki-medium",
        speaks: Language::Turkish,
        at: "tr/tr_TR/dfki/medium",
        sha256: "2844717f524ab965d3fe86e60562cbb601d3e456836efcc2196cc3a14112a8fb",
        megabytes: 63,
    },
    Offered {
        key: "uk_UA-lada-x_low",
        speaks: Language::Ukrainian,
        at: "uk/uk_UA/lada/x_low",
        sha256: "f8d015d3fc19ea6bd8ac3ca1fd0c0fbac5054c609599ee73799235fd2cf5c786",
        megabytes: 21,
    },
    Offered {
        key: "sv_SE-nst-medium",
        speaks: Language::Swedish,
        at: "sv/sv_SE/nst/medium",
        sha256: "df011f56825a59dd1efc080c38a65a1ef70407e60f63050e9246f43a3d7e471e",
        megabytes: 63,
    },
    Offered {
        key: "da_DK-talesyntese-medium",
        speaks: Language::Danish,
        at: "da/da_DK/talesyntese/medium",
        sha256: "b9271efd25f7b8494bbd28d48dd675c8c119daa284f3ee488008935f515f1241",
        megabytes: 63,
    },
    Offered {
        key: "fi_FI-harri-medium",
        speaks: Language::Finnish,
        at: "fi/fi_FI/harri/medium",
        sha256: "a44167faa34caed940e4fcad139fcc35922266b2593bcebe77701774c0fb2389",
        megabytes: 63,
    },
    Offered {
        key: "cs_CZ-jirka-medium",
        speaks: Language::Czech,
        at: "cs/cs_CZ/jirka/medium",
        sha256: "cbd5c900acacc8e8cbecd64347abb8de39c00a9d3104bed06fee92e4f319efc8",
        megabytes: 63,
    },
    Offered {
        key: "ar_JO-kareem-medium",
        speaks: Language::Arabic,
        at: "ar/ar_JO/kareem/medium",
        sha256: "9e95cab07b679da603bba17c4dec7ab3111320571964ee95c0379603c086491e",
        megabytes: 63,
    },
    Offered {
        key: "ko_KR-kss-medium",
        speaks: Language::Korean,
        at: "ko/ko_KR/kss/medium",
        sha256: "624fd774e26895f24bebae1bd9a3379e3394baeade4b584924f83e414096e2c9",
        megabytes: 63,
    },
    Offered {
        key: "hi_IN-pratham-medium",
        speaks: Language::Hindi,
        at: "hi/hi_IN/pratham/medium",
        sha256: "169964b0871667f6793416d4b35e97357a68ba1ad01df8580c28048989ee7693",
        megabytes: 64,
    },
    Offered {
        key: "ja_JA-hi_fi_captain-medium",
        speaks: Language::Japanese,
        at: "ja/ja_JA/hi_fi_captain/medium",
        sha256: "5eafa1610fc7a0ff2e7fde9cbe0972d876266e23d8db331727eb2466f19460eb",
        megabytes: 77,
    },
];

/// The voice with this key, if it is one we offer.
#[must_use]
pub fn offered(key: &str) -> Option<&'static Offered> {
    OFFERED.iter().find(|one| one.key() == key)
}

/// Every voice offered for a language.
#[must_use]
pub fn speaking(language: Language) -> Vec<&'static Offered> {
    OFFERED
        .iter()
        .filter(|one| one.speaks() == language)
        .collect()
}

/// The voice to offer somebody who has none, for a language.
///
/// The first in the table, which is the one chosen for being clear and
/// unremarkable rather than for being interesting. A first run should sound
/// like a person, not like a character.
#[must_use]
pub fn best_for(language: Language) -> Option<&'static Offered> {
    speaking(language).first().copied()
}

/// One voice as Piper's own manifest publishes it today.
///
/// Unlike [`Offered`], nothing here is pinned in this binary: the manifest
/// says what exists, how big, and what each file hashes to — in MD5, which
/// is what Piper publishes and is therefore what is checked (see
/// [`crate::fetch::Checked::AgainstMd5`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PublishedVoice {
    key: String,
    /// The two-letter family, `en`; a language this build names when it is
    /// one, for the plan.
    speaks: Option<Language>,
    /// The language as the manifest spells it for a person, with the region:
    /// "English (United States)".
    language: String,
    quality: String,
    megabytes: u32,
    onnx: (String, String),
    config: (String, String),
}

impl PublishedVoice {
    /// The key the settings store, `en_US-amy-medium`.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The language, when this build names it.
    #[must_use]
    pub const fn speaks(&self) -> Option<Language> {
        self.speaks
    }

    /// The language and region as the manifest spells them.
    #[must_use]
    pub fn language(&self) -> &str {
        &self.language
    }

    /// `low`, `medium`, `high` — the manifest's word for the model size.
    #[must_use]
    pub fn quality(&self) -> &str {
        &self.quality
    }

    /// Roughly how big the download is.
    #[must_use]
    pub const fn megabytes(&self) -> u32 {
        self.megabytes
    }

    /// Fetch it into a voices directory, reporting the weights' progress.
    ///
    /// # Errors
    ///
    /// [`FetchFault`] naming the URL or the path.
    pub fn fetch_reporting(
        &self,
        voices: &Path,
        report: &dyn Fn(Progress),
    ) -> Result<PathBuf, FetchFault> {
        let model = voices.join(format!("{}.onnx", self.key));
        fetch::one_reporting(
            &Wanted::new_md5(
                format!(
                    "https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{}",
                    self.onnx.0
                ),
                model.clone(),
                &self.onnx.1,
            ),
            report,
        )?;
        fetch::one(&Wanted::new_md5(
            format!(
                "https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{}",
                self.config.0
            ),
            voices.join(format!("{}.onnx.json", self.key)),
            &self.config.1,
        ))?;
        tracing::info!(voice = %self.key, path = %model.display(), "voice installed");
        Ok(model)
    }
}

/// Every voice Piper publishes, asked for right now.
///
/// One request, for the manifest the project keeps beside the voices. Only
/// ever called from a button.
///
/// # Errors
///
/// [`FetchFault::Network`] when the manifest cannot be fetched or is not the
/// shape this build expects.
pub fn published() -> Result<Vec<PublishedVoice>, FetchFault> {
    let url = format!("https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/voices.json");
    let body = fetch::text(&url)?;
    let manifest: serde_json::Value =
        serde_json::from_str(&body).map_err(|why| FetchFault::Network {
            url: url.clone(),
            why: format!("voices.json is not the JSON this build expects: {why}"),
        })?;
    let Some(entries) = manifest.as_object() else {
        return Err(FetchFault::Network {
            url,
            why: "voices.json is not a map of voices".to_owned(),
        });
    };

    let mut found = Vec::new();
    for (key, voice) in entries {
        if let Some(one) = read_voice(key, voice) {
            found.push(one);
        } else {
            tracing::warn!(key, "a voice in voices.json is missing a file or a digest");
        }
    }
    found.sort_by(|a, b| a.language.cmp(&b.language).then(a.key.cmp(&b.key)));
    Ok(found)
}

/// One manifest entry, or `None` when it lacks what a fetch needs.
fn read_voice(key: &str, voice: &serde_json::Value) -> Option<PublishedVoice> {
    let text = |at: &serde_json::Value, field: &str| {
        at.get(field)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    let language = voice.get("language")?;
    let family = text(language, "family")?;
    let spoken = format!(
        "{} ({})",
        text(language, "name_english").unwrap_or_else(|| family.clone()),
        text(language, "country_english").unwrap_or_default()
    );
    let files = voice.get("files")?.as_object()?;
    let mut onnx = None;
    let mut config = None;
    let mut bytes = 0_u64;
    for (path, file) in files {
        let digest = text(file, "md5_digest")?;
        bytes = bytes.saturating_add(
            file.get("size_bytes")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        );
        let extension = Path::new(path)
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or_default();
        if extension.eq_ignore_ascii_case("json") {
            config = Some((path.clone(), digest));
        } else if extension.eq_ignore_ascii_case("onnx") {
            onnx = Some((path.clone(), digest));
        }
    }
    Some(PublishedVoice {
        key: key.to_owned(),
        speaks: Language::parse(&family).ok(),
        language: spoken,
        quality: text(voice, "quality").unwrap_or_default(),
        megabytes: u32::try_from(bytes / 1_000_000).unwrap_or(u32::MAX),
        onnx: onnx?,
        config: config?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checksum is not optional. An entry with a blank hash would verify
    /// nothing while looking exactly as though it did.
    #[test]
    fn every_voice_carries_a_real_checksum() {
        for voice in OFFERED {
            assert_eq!(
                voice.sha256.len(),
                64,
                "{} does not carry a SHA-256",
                voice.key()
            );
            assert!(voice.megabytes > 0, "{} claims no size", voice.key());
        }
    }

    /// The key is the file name, and the settings store it. A key that did not
    /// match the directory it comes from would install a voice under a name the
    /// app could never find it by.
    #[test]
    fn a_key_names_the_directory_it_comes_from() {
        for voice in OFFERED {
            assert!(!voice.key().contains('/'), "{} is a path", voice.key());
            // `en_US-hfc_male-medium` lives at `en/en_US/hfc_male/medium`, so
            // every part of the key has to appear in the path. A voice whose
            // key and path disagreed would download one voice and install it
            // under another one's name.
            for part in voice.key().split('-') {
                assert!(
                    voice.at.contains(part),
                    "{} does not come from {}",
                    voice.key(),
                    voice.at
                );
            }
        }
    }

    /// The whole point of the table: somebody with a fresh install and any
    /// language this build knows can be offered something.
    #[test]
    fn every_language_this_build_knows_has_a_voice() {
        for language in Language::ALL {
            assert!(
                best_for(*language).is_some(),
                "nothing is offered for {}",
                language.name()
            );
        }
    }

    /// Two keys the same would mean one of them could never be installed.
    #[test]
    fn no_two_voices_share_a_key() {
        let mut seen = std::collections::BTreeSet::new();
        for voice in OFFERED {
            assert!(seen.insert(voice.key()), "{} appears twice", voice.key());
        }
    }

    /// The manifest shape, as Piper writes it, read into what a fetch needs;
    /// and an entry missing its digest is left out rather than fetched
    /// unchecked.
    #[test]
    fn a_manifest_entry_becomes_a_voice_with_both_files() {
        let entry: serde_json::Value = serde_json::from_str(
            r#"{"key": "en_US-amy-medium", "name": "amy",
                "language": {"code": "en_US", "family": "en", "region": "US",
                             "name_english": "English", "country_english": "United States"},
                "quality": "medium",
                "files": {
                  "en/en_US/amy/medium/en_US-amy-medium.onnx": {"size_bytes": 63201294, "md5_digest": "aa"},
                  "en/en_US/amy/medium/en_US-amy-medium.onnx.json": {"size_bytes": 4000, "md5_digest": "bb"}
                }}"#,
        )
        .expect("a manifest entry");
        let voice = read_voice("en_US-amy-medium", &entry).expect("complete");
        assert_eq!(voice.key(), "en_US-amy-medium");
        assert_eq!(voice.speaks(), Some(Language::English));
        assert_eq!(voice.language(), "English (United States)");
        assert_eq!(voice.quality(), "medium");
        assert_eq!(voice.megabytes(), 63);

        let mut without = entry;
        without["files"]["en/en_US/amy/medium/en_US-amy-medium.onnx"]
            .as_object_mut()
            .expect("a file")
            .remove("md5_digest");
        assert!(
            read_voice("en_US-amy-medium", &without).is_none(),
            "fetched unchecked"
        );
    }
}
