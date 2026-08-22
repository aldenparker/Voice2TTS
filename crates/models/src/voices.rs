//! What voices are installed, and what each of them actually is.
//!
//! A Piper voice is two files: `<key>.onnx` and `<key>.onnx.json`. The JSON
//! carries everything the app needs to know before loading 60 MB of weights —
//! the language, the sample rate, which phonemizer the model was trained
//! against, and the table that turns phonemes into token ids.
//!
//! # Two things 0.7 got wrong here
//!
//! **An unreadable config reported the voice as fine** (`voices.py:71-74`), so
//! the fallback search could pick a voice that could not possibly work. Here a
//! config that will not parse produces [`Advice`] naming the file, and the
//! voice is not in the catalogue at all.
//!
//! **A missing voice loaded whichever one sorted first and left the setting
//! pointing at the absent one** (`tts.py:70`), so every later language check
//! reasoned about a voice that was not the one speaking. The catalogue here
//! reports what is there and substitutes nothing; choosing is
//! [`voice2tts_core::plan`]'s job, out loud.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use unicode_normalization::UnicodeNormalization as _;
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::language::Language;
use voice2tts_core::pcm::SampleRate;

/// How the text reaching this voice has to be turned into phonemes.
///
/// Read from the voice's own config, which names the espeak voice it was
/// trained against. The one thing not taken at face value is Japanese, and the
/// reason is measured rather than assumed — see [`Phonemiser::Japanese`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phonemiser {
    /// espeak-ng, using the voice name the config gives.
    Espeak(String),
    /// `OpenJTalk` for the readings, then espeak-ng for the sounds.
    ///
    /// **espeak-ng cannot read kanji.** Not "reads them poorly" — it does not
    /// have them, and it says so out loud in the phoneme stream:
    /// `私は東京に行きます` comes back as
    /// `tʃˈaɪniːzlˈe̞tə hˈä tʃˈaɪniːzlˈe̞tə …`, which is the literal words
    /// "Chinese letter ha Chinese letter". A voice fed that says it.
    ///
    /// `jpreprocess` has the dictionary espeak lacks, compiled into this
    /// binary. Run first, it turns the same sentence into
    /// `ワタシワトーキョーニイキマス`, which espeak's Japanese voice then
    /// phonemises correctly as `wˌätäɕˌiwätˌo̞o̞kʲo̞o̞nˌiːkimˈäsɯᵝ`.
    ///
    /// So the two are not alternatives. Japanese needs both, in that order,
    /// and the string is the espeak voice for the second half.
    Japanese(String),
    /// The characters of the text are the phonemes. Used by voices trained on
    /// an alphabet directly.
    Text,
}

/// The three numbers that shape how a voice sounds.
///
/// Defaults live in the voice's config because they were chosen when it was
/// trained. Overriding them is a per-voice setting, not a global one.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct Inference {
    /// How much randomness in the acoustic model. Higher is more expressive
    /// and less stable.
    pub noise_scale: f32,
    /// Speaking rate. Higher is slower, which reads backwards and is what
    /// Piper means by it.
    pub length_scale: f32,
    /// Randomness in phoneme durations.
    pub noise_w: f32,
}

impl Default for Inference {
    /// Piper's own defaults, for a config that omits the section.
    fn default() -> Self {
        Self {
            noise_scale: 0.667,
            length_scale: 1.0,
            noise_w: 0.8,
        }
    }
}

/// Everything a voice's `.onnx.json` says, in our own shapes.
///
/// Private fields, and the only way in is [`VoiceConfig::parse`]. The raw
/// deserialised form is a separate private type for exactly the reason
/// [`voice2tts_core::settings::RawSettings`] is: the file is permissive and
/// what the app runs on must not be.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct VoiceConfig {
    rate: SampleRate,
    phonemiser: Phonemiser,
    speaks: Option<Language>,
    speakers: u32,
    inference: Inference,
    phoneme_ids: HashMap<String, Vec<i64>>,
    longest_phoneme: usize,
}

/// The shape of the file, exactly as Piper writes it.
#[derive(Debug, Deserialize)]
struct RawConfig {
    audio: RawAudio,
    #[serde(default)]
    espeak: Option<RawEspeak>,
    #[serde(default)]
    phoneme_type: Option<String>,
    #[serde(default)]
    language: Option<RawLanguage>,
    #[serde(default)]
    num_speakers: Option<u32>,
    #[serde(default)]
    inference: Option<Inference>,
    phoneme_id_map: HashMap<String, Vec<i64>>,
}

/// The `audio` block.
#[derive(Debug, Deserialize)]
struct RawAudio {
    sample_rate: u32,
}

/// The `espeak` block.
#[derive(Debug, Deserialize)]
struct RawEspeak {
    voice: String,
}

/// The `language` block. `family` is the two-letter code; the rest is display
/// text we have our own copy of.
#[derive(Debug, Deserialize)]
struct RawLanguage {
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

/// Why a voice config cannot be used.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BadVoice {
    /// The file could not be read.
    #[error("{path} cannot be read: {why}")]
    Unreadable {
        /// Which file.
        path: String,
        /// What the filesystem said.
        why: String,
    },
    /// The file is not the JSON Piper writes.
    #[error("{path} is not a Piper voice config: {why}")]
    NotAConfig {
        /// Which file.
        path: String,
        /// What the parser said.
        why: String,
    },
    /// A rate no device or model works at.
    #[error("{path} claims a sample rate of {rate} Hz, which is not one")]
    ImpossibleRate {
        /// Which file.
        path: String,
        /// What it said.
        rate: u32,
    },
    /// Without a phoneme table there is nothing to feed the model.
    #[error("{path} has an empty phoneme table, so nothing could be spoken")]
    NoPhonemes {
        /// Which file.
        path: String,
    },
}

impl VoiceConfig {
    /// Read a voice's `.onnx.json`.
    ///
    /// # Errors
    ///
    /// [`BadVoice`] naming the file and what is wrong with it. Never a silent
    /// default: a voice whose config we cannot read is a voice we must not
    /// claim is installed.
    pub fn parse(path: &Path) -> Result<Self, BadVoice> {
        let text = fs::read_to_string(path).map_err(|why| BadVoice::Unreadable {
            path: path.display().to_string(),
            why: why.to_string(),
        })?;
        let raw: RawConfig =
            serde_json::from_str(&text).map_err(|why| BadVoice::NotAConfig {
                path: path.display().to_string(),
                why: why.to_string(),
            })?;

        let rate = SampleRate::try_new(raw.audio.sample_rate).map_err(|_ignored| {
            BadVoice::ImpossibleRate {
                path: path.display().to_string(),
                rate: raw.audio.sample_rate,
            }
        })?;
        if raw.phoneme_id_map.is_empty() {
            return Err(BadVoice::NoPhonemes {
                path: path.display().to_string(),
            });
        }

        // `text` is the one type that means "no phonemizer at all". Everything
        // else goes through espeak with whatever voice the config names,
        // because that is what the phoneme table in these files is written in.
        //
        // Japanese is then re-routed, and not because of what the config says.
        // espeak-ng has no kanji at all, so ANY voice whose espeak voice is
        // Japanese needs the readings looked up first, whether its config says
        // `phoneme_type: japanese` or `espeak`.
        let phonemiser = if raw.phoneme_type.as_deref() == Some("text") {
            Phonemiser::Text
        } else {
            let voice = raw
                .espeak
                .map(|block| block.voice)
                .or_else(|| raw.language.as_ref().and_then(|l| l.family.clone()))
                .unwrap_or_else(|| "en-us".to_owned());
            let base = voice.split('-').next().unwrap_or(&voice);
            if base.eq_ignore_ascii_case("ja") {
                Phonemiser::Japanese(voice)
            } else {
                Phonemiser::Espeak(voice)
            }
        };

        // An unrecognised language is `None`, not a guess. A voice for a
        // language this build does not list is perfectly usable; the plan
        // simply has no opinion about whether it matches, which is correct.
        let speaks = raw.language.as_ref().and_then(|block| {
            block
                .family
                .as_deref()
                .or(block.code.as_deref())
                .and_then(|code| Language::parse(code.get(..2).unwrap_or(code)).ok())
        });

        let longest_phoneme = raw
            .phoneme_id_map
            .keys()
            .map(|key| key.chars().count())
            .max()
            .unwrap_or(1);

        Ok(Self {
            rate,
            phonemiser,
            speaks,
            speakers: raw.num_speakers.unwrap_or(1).max(1),
            inference: raw.inference.unwrap_or_default(),
            phoneme_ids: raw.phoneme_id_map,
            longest_phoneme,
        })
    }

    /// The rate this voice produces. Not the rate anything else wants.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// How to turn text into the symbols this voice was trained on.
    #[must_use]
    pub const fn phonemiser(&self) -> &Phonemiser {
        &self.phonemiser
    }

    /// The language it declares, if this build knows the code.
    #[must_use]
    pub const fn speaks(&self) -> Option<Language> {
        self.speaks
    }

    /// How many speakers the model carries. One for most voices.
    #[must_use]
    pub const fn speakers(&self) -> u32 {
        self.speakers
    }

    /// The defaults chosen when this voice was trained.
    #[must_use]
    pub const fn inference(&self) -> Inference {
        self.inference
    }

    /// Turn a phoneme string into the token ids the model takes.
    ///
    /// # Longest match, not per character
    ///
    /// The table has multi-codepoint entries — `aɪ`, `aʊ`, `ɔɪ`, `eɪ`, `oʊ` are
    /// in every one of these files. `piper-rs` deserialises its keys as `char`
    /// and therefore **cannot load any of these voices at all**; the naive fix
    /// of looking up one character at a time loads them and then silently
    /// mispronounces every diphthong. So the scan is greedy: the longest key
    /// that matches at this position wins.
    ///
    /// A symbol not in the table is dropped, which is what Piper itself does.
    /// It is counted, so the caller can tell "phonemised into nothing" from
    /// "phonemised into something".
    #[must_use]
    pub fn to_ids(&self, phonemes: &str) -> (Vec<i64>, usize) {
        let first = |symbol: &str| {
            self.phoneme_ids
                .get(symbol)
                .and_then(|ids| ids.first())
                .copied()
        };
        let pad = first("_").unwrap_or(0);
        let bos = first("^").unwrap_or(0);
        let eos = first("$").unwrap_or(0);

        let mut ids = vec![bos];
        let mut dropped = 0_usize;
        let symbols: Vec<char> = phonemes.chars().collect();
        let mut at = 0_usize;
        while at < symbols.len() {
            let mut matched = None;
            let furthest = self.longest_phoneme.min(symbols.len() - at);
            for width in (1..=furthest).rev() {
                let candidate: String = symbols[at..at + width].iter().collect();
                if let Some(id) = first(&candidate) {
                    matched = Some((id, width));
                    break;
                }
            }
            // Nothing matched as written. Before giving up on the symbol, try
            // it without its accent: espeak's Japanese emits `ä` where this
            // table has only `a`, and dropping it loses the vowel rather than
            // its colour. `o̞` costs nothing here because the mark is already a
            // separate character, but `ä` is one codepoint and would vanish.
            let matched = matched.or_else(|| {
                let symbol = symbols.get(at)?;
                let base = symbol.nfd().next()?;
                (base != *symbol)
                    .then(|| first(&base.to_string()))?
                    .map(|id| (id, 1))
            });

            if let Some((id, width)) = matched {
                ids.push(id);
                ids.push(pad);
                at += width;
            } else {
                dropped += 1;
                at += 1;
            }
        }
        ids.push(eos);
        (ids, dropped)
    }
}

/// One installed voice: where its files are and what its config says.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Installed {
    key: String,
    model: PathBuf,
    config: VoiceConfig,
}

impl Installed {
    /// The key, which is the file name without `.onnx` and what the settings
    /// file stores.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The weights.
    #[must_use]
    pub fn model(&self) -> &Path {
        &self.model
    }

    /// What its config says.
    #[must_use]
    pub const fn config(&self) -> &VoiceConfig {
        &self.config
    }
}

/// Every voice in a directory, with everything that was wrong with the rest.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Catalogue {
    installed: Vec<Installed>,
}

impl Catalogue {
    /// Read a voices directory.
    ///
    /// Never fails. A directory that is missing entirely is an empty catalogue
    /// and one piece of advice — which is the state of a fresh install, and the
    /// interface has something to say about it rather than a crash to report.
    #[must_use]
    pub fn scan(root: &Path) -> (Self, Vec<Advice>) {
        let mut installed = Vec::new();
        let mut advice = Vec::new();

        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(why) => {
                advice.push(Advice::serious(
                    format!(
                        "No voices are installed: {} cannot be read ({why}). The voice library \
                         can fetch one.",
                        root.display()
                    ),
                    Where::Voice,
                ));
                return (Self { installed }, advice);
            }
        };

        let mut keys: Vec<String> = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            match entry.file_name().into_string() {
                Ok(name) => {
                    if let Some(key) = name.strip_suffix(".onnx") {
                        keys.push(key.to_owned());
                    }
                }
                // A file that looks like a voice and has a name this app
                // cannot read would otherwise vanish without a trace --
                // somebody put it there and deserves to know why it is not
                // in the list.
                Err(name) => {
                    let shown = name.to_string_lossy().into_owned();
                    let looks_like_a_voice = std::path::Path::new(&shown)
                        .extension()
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"));
                    if looks_like_a_voice {
                        advice.push(Advice::serious(
                            format!(
                                "{shown} is not a file name this app can read, so that \
                                 voice is not offered. Rename it to plain letters."
                            ),
                            Where::Voice,
                        ));
                    }
                }
            }
        }
        keys.sort();

        for key in keys {
            let model = root.join(format!("{key}.onnx"));
            let config = root.join(format!("{key}.onnx.json"));
            match VoiceConfig::parse(&config) {
                Ok(config) => installed.push(Installed { key, model, config }),
                Err(why) => advice.push(Advice::serious(
                    format!("The voice {key} cannot be used: {why}"),
                    Where::Voice,
                )),
            }
        }

        tracing::info!(count = installed.len(), root = %root.display(), "voices scanned");
        (Self { installed }, advice)
    }

    /// Every usable voice, sorted by key.
    #[must_use]
    pub fn installed(&self) -> &[Installed] {
        &self.installed
    }

    /// One voice by key.
    #[must_use]
    pub fn find(&self, key: &str) -> Option<&Installed> {
        self.installed.iter().find(|one| one.key() == key)
    }

    /// Every key that declares this language.
    #[must_use]
    pub fn speaking(&self, language: Language) -> Vec<&Installed> {
        self.installed
            .iter()
            .filter(|one| one.config().speaks() == Some(language))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config written by the test, never one that happens to be on this
    /// machine. Four checks in 0.7 passed here and failed in CI because they
    /// quietly needed a downloaded model.
    fn write_config(dir: &Path, key: &str, body: &str) {
        fs::create_dir_all(dir).expect("a temporary directory");
        fs::write(dir.join(format!("{key}.onnx")), b"not really a model")
            .expect("the placeholder weights");
        fs::write(dir.join(format!("{key}.onnx.json")), body).expect("the config");
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("voice2tts-tests").join(name);
        let _ignored = fs::remove_dir_all(&dir);
        dir
    }

    const ENGLISH: &str = r#"{
      "audio": { "sample_rate": 22050 },
      "espeak": { "voice": "en-us" },
      "phoneme_type": "espeak",
      "language": { "code": "en_US", "family": "en" },
      "num_speakers": 1,
      "inference": { "noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8 },
      "phoneme_id_map": {
        "_": [0], "^": [1], "$": [2], " ": [3],
        "a": [10], "ɪ": [11], "t": [12], "aɪ": [99]
      }
    }"#;

    #[test]
    fn a_config_says_what_the_voice_is() {
        let dir = scratch("config-basics");
        write_config(&dir, "en_test", ENGLISH);
        let config = VoiceConfig::parse(&dir.join("en_test.onnx.json")).expect("valid");

        assert_eq!(config.rate().into_inner(), 22_050);
        assert_eq!(config.speaks(), Some(Language::English));
        assert_eq!(config.speakers(), 1);
        assert_eq!(config.phonemiser(), &Phonemiser::Espeak("en-us".to_owned()));
    }

    /// The bug that stops `piper-rs` loading any of these voices, and the
    /// subtler one that a naive fix introduces. `aɪ` is one phoneme, not two.
    #[test]
    fn a_diphthong_is_one_symbol_not_two() {
        let dir = scratch("diphthong");
        write_config(&dir, "en_test", ENGLISH);
        let config = VoiceConfig::parse(&dir.join("en_test.onnx.json")).expect("valid");

        let (ids, dropped) = config.to_ids("aɪ");
        assert_eq!(dropped, 0);
        assert_eq!(
            ids,
            vec![1, 99, 0, 2],
            "bos, the diphthong, pad, eos -- not two separate vowels"
        );

        // And the two characters separately are still available where they
        // genuinely appear on their own.
        let (apart, _) = config.to_ids("at");
        assert_eq!(apart, vec![1, 10, 0, 12, 0, 2]);
    }

    /// A symbol the voice was not trained on is dropped, as Piper does -- but
    /// it is counted, so "phonemised into nothing" is distinguishable from
    /// "phonemised".
    #[test]
    fn an_unknown_symbol_is_counted_rather_than_hidden() {
        let dir = scratch("unknown-symbol");
        write_config(&dir, "en_test", ENGLISH);
        let config = VoiceConfig::parse(&dir.join("en_test.onnx.json")).expect("valid");

        let (ids, dropped) = config.to_ids("zzz");
        assert_eq!(dropped, 3);
        assert_eq!(ids, vec![1, 2], "nothing between the markers");
    }

    /// The 0.7 bug: an unreadable config reported the voice as fine, so the
    /// fallback search could pick a broken one.
    #[test]
    fn a_config_that_will_not_parse_is_reported_and_excluded() {
        let dir = scratch("bad-config");
        write_config(&dir, "good", ENGLISH);
        write_config(&dir, "broken", "{ this is not json");

        let (catalogue, advice) = Catalogue::scan(&dir);
        assert_eq!(catalogue.installed().len(), 1, "only the good one");
        assert_eq!(catalogue.installed()[0].key(), "good");
        assert_eq!(advice.len(), 1, "{advice:?}");
        assert!(advice[0].text().contains("broken"), "{}", advice[0].text());
        assert!(catalogue.find("broken").is_none());
    }

    #[test]
    fn a_missing_directory_is_a_fresh_install_not_a_crash() {
        let (catalogue, advice) = Catalogue::scan(&scratch("never-created"));
        assert!(catalogue.installed().is_empty());
        assert_eq!(advice.len(), 1, "and the user is told: {advice:?}");
    }

    #[test]
    fn a_rate_of_zero_is_refused() {
        let dir = scratch("zero-rate");
        write_config(
            &dir,
            "en_test",
            r#"{ "audio": { "sample_rate": 0 }, "phoneme_id_map": { "a": [1] } }"#,
        );
        let refused = VoiceConfig::parse(&dir.join("en_test.onnx.json"));
        assert!(
            matches!(refused, Err(BadVoice::ImpossibleRate { .. })),
            "{refused:?}"
        );
    }

    #[test]
    fn an_empty_phoneme_table_is_refused() {
        let dir = scratch("no-phonemes");
        write_config(
            &dir,
            "en_test",
            r#"{ "audio": { "sample_rate": 22050 }, "phoneme_id_map": {} }"#,
        );
        let refused = VoiceConfig::parse(&dir.join("en_test.onnx.json"));
        assert!(
            matches!(refused, Err(BadVoice::NoPhonemes { .. })),
            "{refused:?}"
        );
    }

    /// A voice for a language this build does not list is usable; the plan just
    /// has no opinion about whether it matches. Guessing produced a wrong
    /// warning on every custom voice in 0.7.
    #[test]
    fn a_language_we_do_not_list_is_none_rather_than_a_guess() {
        let dir = scratch("unknown-language");
        write_config(
            &dir,
            "cy_test",
            r#"{ "audio": { "sample_rate": 22050 },
                 "language": { "code": "cy_GB", "family": "cy" },
                 "phoneme_id_map": { "a": [1] } }"#,
        );
        let config = VoiceConfig::parse(&dir.join("cy_test.onnx.json")).expect("valid");
        assert_eq!(config.speaks(), None);
    }

    /// A config with no `phoneme_type` is an espeak voice, which is what every
    /// Piper voice predating the field is.
    #[test]
    fn an_absent_phoneme_type_means_espeak() {
        let dir = scratch("no-phoneme-type");
        write_config(
            &dir,
            "en_test",
            r#"{ "audio": { "sample_rate": 22050 },
                 "espeak": { "voice": "en-gb" },
                 "phoneme_id_map": { "a": [1] } }"#,
        );
        let config = VoiceConfig::parse(&dir.join("en_test.onnx.json")).expect("valid");
        assert_eq!(config.phonemiser(), &Phonemiser::Espeak("en-gb".to_owned()));
    }

    #[test]
    fn voices_can_be_found_by_language() {
        let dir = scratch("by-language");
        write_config(&dir, "en_one", ENGLISH);
        write_config(&dir, "en_two", ENGLISH);
        let (catalogue, advice) = Catalogue::scan(&dir);
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(catalogue.speaking(Language::English).len(), 2);
        assert!(catalogue.speaking(Language::German).is_empty());
    }
}
