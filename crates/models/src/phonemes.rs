//! Text into the symbols a voice was trained on.
//!
//! Piper models do not read text. They read a sequence of token ids drawn from
//! a table in the voice's own config, and getting from one to the other is two
//! steps: text to phonemes (here), phonemes to ids
//! ([`crate::voices::VoiceConfig::to_ids`]).
//!
//! # Compiled in, not downloaded
//!
//! espeak-ng is built from source and linked into the binary. 0.7 shipped
//! phonemisation as an optional download, and three of its last four bug
//! reports were that download failing in a way nothing noticed until an
//! utterance produced 0.0 s of audio.
//!
//! # Not silence
//!
//! Every function here reports "phonemised into nothing" as a fault. That is
//! the 0.7 failure exactly: Piper caught an error, returned an empty buffer,
//! and the app went on reporting that it was speaking.
//!
//! # espeak-ng has one global voice, and it is not thread-safe
//!
//! `espeak_SetVoiceByName` sets process-wide state, and the phonemiser then
//! reads it. Two threads asking for two languages at once do not get one
//! answer each — they interleave, and *both* calls fail with
//! `Failed to set voice`, naming a language that is installed and correct.
//!
//! Found the hard way: these tests passed one at a time and failed under
//! `cargo test`, which is the same shape as a bug that would appear only when
//! a translated utterance and a typed one overlapped. So every call takes a
//! lock. It costs nothing — phonemisation is microseconds beside a forward
//! pass — and it makes the constraint impossible to forget.

use std::sync::{Mutex, OnceLock, PoisonError};

use jpreprocess::DefaultTokenizer;
use jpreprocess::{JPreprocess, SystemDictionaryConfig, kind::JPreprocessDictionaryKind};

use crate::voices::Phonemiser;

/// Serialises access to espeak-ng's single global voice.
///
/// Guards nothing of ours; the data it protects lives in a C library. See the
/// module documentation for what happens without it. `pub(crate)` because
/// the data-path question in [`crate::espeak`] touches the same globals, and
/// the one place that bit was the test runner: a probe of espeak's path
/// buffer landing mid-phonemisation on another thread.
pub(crate) static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The Japanese dictionary, loaded once.
///
/// Forty megabytes of compiled NAIST-JDIC, built into the binary and unpacked
/// on first use. 0.7 downloaded this at runtime and three of its last four bug
/// reports were that download.
/// The engine, or the reason it could not open — kept, so the failure the
/// user sees names the actual problem instead of a guess.
static JAPANESE: OnceLock<Result<JPreprocess<DefaultTokenizer>, String>> = OnceLock::new();

/// The field in a `jpreprocess` frontend line that holds the katakana reading.
///
/// The line is comma-separated in `OpenJTalk`'s own order:
/// `surface,pos,…,orig,read,pron,accent,chain_rule,chain_flag`. `pron` is the
/// one that carries devoicing and long vowels, which `read` does not.
const PRON: usize = 9;

/// Why some text could not be turned into phonemes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PhonemeFault {
    /// espeak-ng refused, usually because the voice name is not one it has.
    #[error("espeak-ng cannot phonemise {language:?}: {why}")]
    Espeak {
        /// The voice name from the config.
        language: String,
        /// What espeak said.
        why: String,
    },
    /// The text produced no symbols at all.
    ///
    /// Distinct from an empty input: this is text that went in and nothing came
    /// out, which means the far end would hear silence with nothing explaining
    /// it. 0.7 shipped that for three releases.
    #[error("{text:?} phonemised into nothing, so there would be nothing to speak")]
    Nothing {
        /// What was asked for, quoted back.
        text: String,
    },
    /// The Japanese dictionary would not load.
    ///
    /// It is compiled into the binary, so this means the binary itself is
    /// damaged rather than that something is missing — which is a different
    /// conversation with a user, and worth saying differently.
    #[error(
        "the built-in Japanese dictionary will not load ({why}); this build is damaged"
    )]
    NoDictionary {
        /// What `jpreprocess` said.
        why: String,
    },
}

/// Turn text into the phoneme string this voice expects.
///
/// # Errors
///
/// [`PhonemeFault`] when espeak refuses the language, or when the text yields
/// no symbols at all.
pub fn phonemise(text: &str, how: &Phonemiser) -> Result<String, PhonemeFault> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        // Nothing in, nothing out. Not a fault -- the caller asked for silence
        // and gets it, and can tell that apart from text that vanished.
        return Ok(String::new());
    }

    let phonemes = match how {
        Phonemiser::Text => trimmed.to_owned(),
        Phonemiser::Espeak(voice) => {
            // A poisoned lock means another thread panicked mid-phonemisation.
            // Recovering is right: the next `SetVoiceByName` re-establishes
            // every piece of state this guards, so there is nothing left
            // half-written to protect anybody from.
            let _serialised = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
            through_espeak(trimmed, voice)?
        }
        Phonemiser::Japanese(voice) => {
            let kana = readings_of(trimmed)?;
            tracing::debug!(text = trimmed, kana = %kana, "read the kanji");
            let _serialised = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
            through_espeak(&kana, voice)?
        }
    };

    if phonemes.trim().is_empty() {
        return Err(PhonemeFault::Nothing {
            text: trimmed.to_owned(),
        });
    }
    Ok(phonemes)
}

/// Turn Japanese text into the katakana it is read as.
///
/// This is the step espeak-ng cannot do. `OpenJTalk`'s dictionary knows that
/// 東京 is トーキョー and 行きます is イキマス; espeak knows only that they are
/// characters, and says so.
///
/// The `pron` field is used rather than `read` because it carries the long
/// vowels and devoicing that the reading alone does not — デス’ rather than
/// デス. The accent mark itself is dropped: it means something to a synthesiser
/// driven by full-context labels and nothing to espeak.
///
/// # Errors
///
/// [`PhonemeFault::NoDictionary`] when the built-in dictionary will not load,
/// which means the binary is damaged rather than that something is missing.
fn readings_of(text: &str) -> Result<String, PhonemeFault> {
    let engine = JAPANESE
        .get_or_init(|| open_dictionary().map_err(|why| why.to_string()))
        .as_ref()
        .map_err(|why| PhonemeFault::NoDictionary {
            why: format!("the compiled-in NAIST-JDIC could not be opened: {why}"),
        })?;

    let Ok(lines) = engine.run_frontend(text) else {
        // Text the tokenizer cannot make sense of is not a failure: whatever
        // it is, espeak can still try. Falling back here is the difference
        // between a stray character costing one word and costing the sentence.
        tracing::warn!(text, "could not read this as Japanese; using it as written");
        return Ok(text.to_owned());
    };

    let mut kana = String::with_capacity(text.len());
    for line in &lines {
        if let Some(pron) = line.split(',').nth(PRON) {
            // `*` is `OpenJTalk` for "no reading", and the accent mark is for
            // a synthesiser that reads labels rather than sounds.
            for symbol in pron.chars().filter(|c| *c != '’' && *c != '*') {
                kana.push(symbol);
            }
        }
    }
    if kana.trim().is_empty() {
        return Ok(text.to_owned());
    }
    Ok(kana)
}

/// Load the compiled-in Japanese dictionary.
fn open_dictionary()
-> Result<JPreprocess<DefaultTokenizer>, jpreprocess::error::JPreprocessError> {
    let system =
        SystemDictionaryConfig::Bundled(JPreprocessDictionaryKind::NaistJdic).load()?;
    Ok(JPreprocess::with_dictionaries(system, None))
}

/// Run espeak, falling back to the base language when the exact voice is not
/// one it has.
///
/// espeak's voice names are not language tags. `en-us` is a voice; `en-gb` is
/// not — the British voice is called `en`, and asking for `en-gb` fails. Piper
/// voice configs name whichever the person who trained them happened to write,
/// and a config we cannot honour exactly should still speak the right language
/// rather than nothing at all.
///
/// So: the exact name, then the part before the first `-`, then give up and
/// say which name failed. The middle step is principle 8 — degrade, and say so
/// — and it is the difference between a British voice sounding slightly
/// American and a British voice being silent.
///
/// Caller holds [`ONE_AT_A_TIME`].
fn through_espeak(text: &str, voice: &str) -> Result<String, PhonemeFault> {
    // espeak returns one string per sentence. Joining with a space keeps the
    // sentence boundary audible: the model was trained on text with spaces
    // between clauses, and running them together produces one long breathless
    // utterance.
    let exact = espeak_rs::text_to_phonemes(text, voice, None);
    let Err(refused) = exact else {
        return exact
            .map(|spoken| spoken.join(" "))
            .map_err(|why| PhonemeFault::Espeak {
                language: voice.to_owned(),
                why: why.to_string(),
            });
    };

    let base = voice.split('-').next().unwrap_or(voice);
    if base != voice
        && let Ok(spoken) = espeak_rs::text_to_phonemes(text, base, None)
    {
        tracing::warn!(
            asked = voice,
            used = base,
            "espeak-ng has no voice by that name; using the base language, \
             so the accent will not be the one the voice was trained on"
        );
        return Ok(spoken.join(" "));
    }

    Err(PhonemeFault::Espeak {
        language: voice.to_owned(),
        why: refused.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `text` phonemizer is the identity, which is what a voice trained on
    /// an alphabet directly needs.
    #[test]
    fn text_phonemes_are_the_text() {
        let out = phonemise("  hello  ", &Phonemiser::Text).expect("nothing to fail");
        assert_eq!(out, "hello");
    }

    /// Empty in, empty out, and it is not an error. The caller asked for
    /// nothing.
    #[test]
    fn nothing_asked_for_is_not_a_fault() {
        assert_eq!(phonemise("   ", &Phonemiser::Text), Ok(String::new()));
        let espeak = Phonemiser::Espeak("en-us".to_owned());
        assert_eq!(phonemise("", &espeak), Ok(String::new()));
    }

    /// espeak-ng is compiled in, so this test needs nothing downloaded -- which
    /// is the whole reason the Japanese add-on stops existing.
    #[test]
    fn english_goes_through_espeak() {
        let out = phonemise("test", &Phonemiser::Espeak("en-us".to_owned()))
            .expect("espeak-ng is linked into this binary");
        assert!(!out.is_empty(), "phonemised into nothing");
        assert!(
            out.chars().any(|c| !c.is_ascii_alphanumeric()),
            "IPA, not the original letters: {out:?}"
        );
    }

    /// The claim that removes 0.7's Japanese add-on. If this fails, the add-on
    /// has to come back, so it is a test rather than a sentence in a document.
    #[test]
    fn japanese_needs_nothing_downloaded() {
        let out = phonemise("こんにちは", &Phonemiser::Japanese("ja".to_owned()))
            .expect("both halves are compiled into this binary");
        assert!(!out.trim().is_empty(), "phonemised into nothing");
    }

    /// The reason [`Phonemiser::Japanese`] exists at all. espeak-ng has no
    /// kanji: it emits the literal words "Chinese letter" for them, and a
    /// voice fed that says them. `OpenJTalk` supplies the readings espeak
    /// lacks, and this test is the difference between the two.
    #[test]
    fn kanji_are_read_rather_than_described() {
        let sentence = "私は東京に行きます";

        let described = phonemise(sentence, &Phonemiser::Espeak("ja".to_owned()))
            .expect("espeak has a Japanese voice");
        assert!(
            described.contains("aɪniːz"),
            "espeak was expected to spell out \"Chinese\" here: {described:?}"
        );

        let read = phonemise(sentence, &Phonemiser::Japanese("ja".to_owned()))
            .expect("the dictionary is compiled in");
        assert!(
            !read.contains("aɪniːz"),
            "the kanji were still described rather than read: {read:?}"
        );
        // watashi wa toukyou ni ikimasu, in espeak's Japanese IPA.
        assert!(read.starts_with("wˌätäɕ"), "{read:?}");
    }

    /// Kana need no dictionary, and must survive the trip through one.
    #[test]
    fn kana_are_unchanged_by_the_reading_step() {
        let direct = phonemise("こんにちは", &Phonemiser::Espeak("ja".to_owned()))
            .expect("espeak has a Japanese voice");
        let through = phonemise("こんにちは", &Phonemiser::Japanese("ja".to_owned()))
            .expect("the dictionary is compiled in");
        // こんにちは is read コンニチワ -- the particle は is pronounced "wa",
        // which is a reading espeak alone gets wrong.
        assert!(direct.contains("ihä"), "{direct:?}");
        assert!(
            through.contains("iwä"),
            "the particle は reads as wa: {through:?}"
        );
    }

    /// Text that is not Japanese at all must not vanish. Somebody types an
    /// English name into a Japanese sentence every day.
    #[test]
    fn latin_text_survives_the_japanese_path() {
        let out = phonemise("Voice2TTS", &Phonemiser::Japanese("ja".to_owned()))
            .expect("not a failure");
        assert!(!out.trim().is_empty(), "{out:?}");
    }

    /// The reason [`ONE_AT_A_TIME`] exists. Without the lock this fails, and it
    /// fails by reporting that a language which is installed and correct cannot
    /// be set — so the message points at the wrong thing entirely.
    #[test]
    fn two_languages_at_once_do_not_corrupt_each_other() {
        let asked: Vec<&str> = vec!["en-us", "de", "ja", "fr", "en-gb", "es"];
        let done: Vec<Result<String, PhonemeFault>> = std::thread::scope(|scope| {
            let running: Vec<_> = asked
                .iter()
                .map(|voice| {
                    scope.spawn(move || {
                        phonemise("hello there", &Phonemiser::Espeak((*voice).to_owned()))
                    })
                })
                .collect();
            let mut finished = Vec::new();
            for handle in running {
                finished.push(handle.join().expect("no thread panicked"));
            }
            finished
        });

        for (voice, outcome) in asked.iter().zip(done) {
            let phonemes = outcome.unwrap_or_else(|why| panic!("{voice}: {why}"));
            assert!(!phonemes.trim().is_empty(), "{voice} phonemised to nothing");
        }
    }

    /// A voice name espeak does not have is a fault naming it, not a fallback
    /// to English that mispronounces every word.
    #[test]
    fn a_language_espeak_does_not_have_is_refused() {
        let refused = phonemise("hello", &Phonemiser::Espeak("not-a-language".to_owned()));
        assert!(
            matches!(refused, Err(PhonemeFault::Espeak { .. })),
            "{refused:?}"
        );
    }

    /// espeak's voice names are not language tags: `en-us` is a voice and
    /// `en-gb` is not, because the British voice is called `en`. A Piper config
    /// naming the second should still speak English rather than nothing.
    #[test]
    fn a_regional_name_falls_back_to_its_base_language() {
        let british = phonemise("hello there", &Phonemiser::Espeak("en-gb".to_owned()))
            .expect("degrade to `en` rather than saying nothing");
        assert!(!british.trim().is_empty());
    }
}
