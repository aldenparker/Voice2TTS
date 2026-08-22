//! What the user asked for, checked once at the edge.
//!
//! # Two types, and only one of them can be constructed
//!
//! [`RawSettings`] is exactly what is in the file: permissive, every field
//! optional, unknown keys tolerated. It is never used to run anything.
//!
//! [`Settings`] is what the rest of the app sees. Every field is already legal,
//! because the only way to obtain one is [`RawSettings::parse`]. There is no
//! `validate()` to forget to call and no moment where a half-checked value is
//! in flight — which in 0.7 was every moment between `from_dict` and
//! `validate`, and the reason `review_timeout_s = 0` could reach a caller that
//! trusted it.
//!
//! # Repairs come back
//!
//! `parse` returns `(Settings, Vec<Advice>)`. It cannot log and forget, because
//! it has nowhere to log to — `core` has no I/O. That is the constraint doing
//! design work: a config that was quietly corrected looked identical to one
//! that was right all along, and 0.7 shipped that for three releases.
//!
//! # Illegal states
//!
//! [`Translation`]'s variants carry their own data, so "translating with models
//! but no target language" and "translating by recogniser with a target that is
//! ignored" are not states anyone can write down. 0.7 needed a whole enum plus
//! three loose fields plus a comment to approximate this.

use serde::{Deserialize, Serialize};

use crate::advice::{Advice, Where};
use crate::hotkey::{Hotkey, Key, Modifier};
use crate::language::{Heard, Language};
use crate::modes::{
    ComputeType, RecognitionMode, SttDevice, TriggerMode, UnknownValue, WhisperTask,
};
use crate::substitutions::Rule;
use crate::units::{BeamSize, Gain, ReviewTimeout, ThreadCount, Threads};

/// How speech gets from one language to another, if at all.
///
/// Three variants, each carrying exactly what that way of working needs and
/// nothing it does not. The recogniser can only ever produce English, so there
/// is no target to ignore; a model chain needs both ends, so it has both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Translation {
    /// Speak what was said.
    Off,
    /// A downloaded chain translates it.
    ///
    /// Whether a chain actually exists for this pair is not a settings
    /// question — it depends on what is installed, which `core` deliberately
    /// cannot see. The plan asks a catalogue and produces [`Advice`] if not.
    Models {
        /// What the speaker is saying.
        source: Language,
        /// What the far end should hear.
        target: Language,
    },
    /// The recogniser translates it itself, to English, for free.
    Recogniser {
        /// What the speaker is saying. There is no target: it is always English.
        source: Language,
    },
}

impl Translation {
    /// The language the recogniser must understand.
    ///
    /// `None` when nothing is being translated, in which case the recognition
    /// language setting decides and this type has no opinion.
    #[must_use]
    pub const fn source(self) -> Option<Heard> {
        match self {
            Self::Off => None,
            Self::Models { source, .. } | Self::Recogniser { source } => {
                Some(Heard::new(source))
            }
        }
    }

    /// Whether a downloaded chain has to be loaded.
    ///
    /// Not "is translation on" — the recogniser translates without a chain, and
    /// asking the wrong one of those two questions is how a 0.7 config came to
    /// translate twice.
    #[must_use]
    pub const fn needs_chain(self) -> bool {
        match self {
            Self::Models { .. } => true,
            Self::Off | Self::Recogniser { .. } => false,
        }
    }

    /// What the recogniser is asked for under this setting.
    ///
    /// Derived, never stored, and decided *here*: this enum already carries
    /// everything the decision needs, and it is the one place
    /// `Recogniser` becomes `<|translate|>`. 0.7 had the rule in two modules
    /// where the same literal meant opposite things; 0.8 briefly had it in
    /// two crates, which is the same bug with a compiler watching neither.
    #[must_use]
    pub const fn task(self) -> WhisperTask {
        match self {
            Self::Recogniser { .. } => WhisperTask::Translate,
            Self::Off | Self::Models { .. } => WhisperTask::Transcribe,
        }
    }
}

/// The settings-file words for the three ways of translating, in the order
/// the settings window lists them.
///
/// `pub`, and one copy, because the window's drop-down stores an index into
/// this order and the file stores the word: until this table, the same three
/// words lived privately here and twice again in the window, where nothing
/// could notice them drifting apart.
pub const TRANSLATION_CODES: [&str; 3] = ["off", "models", "recogniser"];

/// Which of the three ways of translating the file asked for.
///
/// Private, and it exists only for the length of [`RawSettings::parse`]. The
/// public type is [`Translation`], whose variants carry their data — but a file
/// stores a bare word, and the word has to be read before there is anything to
/// attach to it. Keeping the two apart is what stops "models" and "no target"
/// ever being held at the same time by anything the rest of the app can see.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Method {
    #[default]
    Off,
    Models,
    Recogniser,
}

impl Method {
    fn parse(text: &str) -> Result<Self, UnknownValue> {
        let trimmed = text.trim();
        // Indexed off [`TRANSLATION_CODES`] so the words the parser accepts
        // are, by construction, the words the window offers.
        match TRANSLATION_CODES
            .iter()
            .position(|code| trimmed.eq_ignore_ascii_case(code))
        {
            Some(0) => Ok(Self::Off),
            Some(1) => Ok(Self::Models),
            Some(_) => Ok(Self::Recogniser),
            None => Err(UnknownValue::new(trimmed, &TRANSLATION_CODES)),
        }
    }
}

/// Everything the app needs to know, already checked.
///
/// `#[non_exhaustive]` with private fields: the only way to make one is to
/// parse it, so no test and no caller can assemble a `Settings` that skipped
/// the checks and then wonder why it behaves differently from a real one.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Settings {
    trigger: TriggerMode,
    recognition: RecognitionMode,
    translation: Translation,
    /// The language spoken, when nothing is being translated.
    speaking: Heard,
    voice: Option<String>,
    microphone: Option<String>,
    speaker: Option<String>,
    model: String,
    device: SttDevice,
    compute: ComputeType,
    beam: BeamSize,
    threads: Threads,
    talk_key: Hotkey,
    clipboard_key: Hotkey,
    stop_key: Hotkey,
    review: Option<ReviewTimeout>,
    monitor_gain: Gain,
    source_rules: Vec<Rule>,
    target_rules: Vec<Rule>,
}

impl Settings {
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

    /// Whether and how speech is translated.
    #[must_use]
    pub const fn translation(&self) -> Translation {
        self.translation
    }

    /// The language the recogniser must understand.
    ///
    /// Taken from the translation source when translating, and from the
    /// recognition-language setting when not. One question, one answer — 0.7
    /// had two fields for this and five places that combined them differently.
    #[must_use]
    pub const fn heard(&self) -> Heard {
        match self.translation.source() {
            Some(source) => source,
            None => self.speaking,
        }
    }

    /// The voice key, as it appears in the voices directory.
    ///
    /// `None` on a fresh install, where no voice has been downloaded yet. An
    /// `Option` rather than an empty string because 0.7's `tts.py` treated the
    /// two the same, loaded whichever voice sorted first, and left the setting
    /// pointing at the absent one — so every later language check reasoned
    /// about a voice that was not the one speaking.
    #[must_use]
    pub fn voice(&self) -> Option<&str> {
        self.voice.as_deref()
    }

    /// Which microphone to listen to, by the name the system reports.
    ///
    /// `None` means the system default. Not an empty string: `""` meaning
    /// "the default" is the ambiguity that made 0.7's device resolution a
    /// chain of three fallbacks, each of which could pick something else.
    #[must_use]
    pub fn microphone(&self) -> Option<&str> {
        self.microphone.as_deref()
    }

    /// Which device to speak into, by the name the system reports.
    ///
    /// For most people this is the virtual cable the far end is listening to,
    /// which is why it is a separate setting from the monitor.
    #[must_use]
    pub fn speaker(&self) -> Option<&str> {
        self.speaker.as_deref()
    }

    /// The recognition model's directory name.
    ///
    /// A name rather than a path: where models live is a platform question and
    /// `core` cannot see a filesystem. The name is also what
    /// [`crate::plan::Recogniser::from_name`] reads to work out what this model
    /// can be asked to do.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Where recognition runs.
    #[must_use]
    pub const fn device(&self) -> SttDevice {
        self.device
    }

    /// What precision it runs at.
    #[must_use]
    pub const fn compute(&self) -> ComputeType {
        self.compute
    }

    /// How many candidates the recogniser carries.
    #[must_use]
    pub const fn beam(&self) -> BeamSize {
        self.beam
    }

    /// The key held to talk, and the one that starts and stops listening.
    ///
    /// One key with two jobs, decided by [`Settings::trigger`]: held down it
    /// records under push-to-talk, and pressed once it starts or stops
    /// listening under voice detection. 0.7 had the same key doing both and
    /// documented it nowhere.
    #[must_use]
    pub const fn talk_key(&self) -> &Hotkey {
        &self.talk_key
    }

    /// The key that speaks whatever is on the clipboard.
    #[must_use]
    pub const fn clipboard_key(&self) -> &Hotkey {
        &self.clipboard_key
    }

    /// The key that stops the voice mid-sentence.
    ///
    /// The one everybody needs and nobody thinks about until the app is
    /// halfway through reading out something they did not mean to send.
    #[must_use]
    pub const fn stop_key(&self) -> &Hotkey {
        &self.stop_key
    }

    /// How many threads the models may use.
    ///
    /// The setting exists because the answer is a trade rather than a maximum:
    /// every thread given to the recogniser is one not available to the voice,
    /// the interface, or whatever the person is actually doing while they talk.
    #[must_use]
    pub const fn threads(&self) -> Threads {
        self.threads
    }

    /// How long to wait for approval, or `None` when review is off.
    ///
    /// An `Option` rather than a bool plus a duration: "review is on but there
    /// is no timeout" is the state that held 0.7's pipeline open forever, and
    /// it is not expressible here.
    #[must_use]
    pub const fn review(&self) -> Option<ReviewTimeout> {
        self.review
    }

    /// The local monitor's gain.
    #[must_use]
    pub const fn monitor_gain(&self) -> Gain {
        self.monitor_gain
    }

    /// Rules that fix what the recogniser misheard.
    ///
    /// They correct the words that were actually said, so they run **before**
    /// translation — otherwise the translator faithfully carries the mistake
    /// across. See [`crate::substitutions`].
    #[must_use]
    pub fn source_rules(&self) -> &[Rule] {
        &self.source_rules
    }

    /// Rules that fix what the voice says badly.
    ///
    /// Pronunciation is a property of the output language, so these run
    /// **after** translation. With translation off the two lists run back to
    /// back over the same text.
    #[must_use]
    pub fn target_rules(&self) -> &[Rule] {
        &self.target_rules
    }
}

/// Exactly what is in the file. Never used to run anything.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct RawSettings {
    /// `ptt`, `vad` or `both`.
    pub trigger: Option<String>,
    /// `sentence` or `streaming`.
    pub recognition: Option<String>,
    /// `off`, `models` or `recogniser`.
    pub translate: Option<String>,
    /// Two-letter code.
    pub speaking: Option<String>,
    /// Two-letter code. Only meaningful with `translate = "models"`.
    pub target: Option<String>,
    /// A voice key from the voices directory.
    pub voice: Option<String>,
    /// A microphone name, exactly as the system reports it.
    pub microphone: Option<String>,
    /// An output device name, exactly as the system reports it.
    pub speaker: Option<String>,
    /// A recognition model's directory name, such as `small` or `base.en`.
    pub model: Option<String>,
    /// `auto`, `cuda` or `cpu`.
    pub device: Option<String>,
    /// `auto`, `int8`, `int8_float16`, `float16` or `float32`.
    pub compute: Option<String>,
    /// 1 to 10.
    pub beam: Option<u8>,
    /// How many threads the models may use. Absent means the app decides.
    pub threads: Option<u16>,
    /// The key held to talk, such as `ctrl+alt+v`.
    pub talk_key: Option<String>,
    /// The key that speaks the clipboard.
    pub clipboard_key: Option<String>,
    /// The key that stops the voice mid-sentence.
    pub stop_key: Option<String>,
    /// Seconds. Absent or `0` means review is off.
    pub review_seconds: Option<u16>,
    /// 0.0 to 4.0.
    pub monitor_gain: Option<f32>,
    /// Rules applied to the transcript, before any translation.
    pub source_rules: Option<Vec<Rule>>,
    /// Rules applied to the text reaching the voice, after any translation.
    pub target_rules: Option<Vec<Rule>>,
}

/// Read one closed-set value, or take the default and say why.
///
/// Every string-valued setting shares this shape: absent is not a problem,
/// present-and-unrecognised is. Written once, because writing it five times is
/// five chances for one of them to fall back quietly — which is exactly what
/// `config.validate()` did to `stt.device`, `stt.compute_type` and `log_level`.
fn or_default<T, F>(raw: Option<&String>, read: F, at: Where, advice: &mut Vec<Advice>) -> T
where
    T: Default,
    F: Fn(&str) -> Result<T, UnknownValue>,
{
    let Some(text) = raw else {
        return T::default();
    };
    match read(text) {
        Ok(value) => value,
        Err(unknown) => {
            advice.push(Advice::serious(
                format!("{unknown}. Using the default instead."),
                at,
            ));
            T::default()
        }
    }
}

impl RawSettings {
    /// Check everything once, and say what could not be honoured.
    ///
    /// Never fails. A settings file is the user's work and a single bad line
    /// must not stop the app starting — but every substitution made on their
    /// behalf comes back in the second half of the pair, and the caller is
    /// expected to show it.
    #[must_use]
    pub fn parse(self) -> (Settings, Vec<Advice>) {
        let mut advice = Vec::new();

        let trigger = or_default(
            self.trigger.as_ref(),
            TriggerMode::parse,
            Where::Triggers,
            &mut advice,
        );
        let asked = or_default(
            self.recognition.as_ref(),
            RecognitionMode::parse,
            Where::Recognition,
            &mut advice,
        );
        let speaking = or_default(
            self.speaking.as_ref(),
            Language::parse,
            Where::Recognition,
            &mut advice,
        );
        let method = or_default(
            self.translate.as_ref(),
            Method::parse,
            Where::Translate,
            &mut advice,
        );

        // Not `or_default`: there is no sensible default target, and inventing
        // one would be the app choosing a language to speak on the user's
        // behalf. Absent stays absent, and the method decides what that means.
        let target = self.target.as_ref().and_then(|text| {
            Language::parse(text)
                .map_err(|unknown| {
                    advice.push(Advice::serious(
                        format!("{unknown}. There is no target language."),
                        Where::Translate,
                    ));
                })
                .ok()
        });

        let device = or_default(
            self.device.as_ref(),
            SttDevice::parse,
            Where::Advanced,
            &mut advice,
        );
        let compute = or_default(
            self.compute.as_ref(),
            ComputeType::parse,
            Where::Advanced,
            &mut advice,
        );

        let translation = plan_translation(method, speaking, target, &mut advice);
        let recognition = settle_recognition(asked, trigger, &mut advice);
        let beam = settle_beam(self.beam, &mut advice);
        let threads = settle_threads(self.threads, &mut advice);
        let talk_key =
            settle_key(self.talk_key.as_deref(), talking(), "talk_key", &mut advice);
        let clipboard_key = settle_key(
            self.clipboard_key.as_deref(),
            clipboarding(),
            "clipboard_key",
            &mut advice,
        );
        let stop_key = settle_key(
            self.stop_key.as_deref(),
            stopping(),
            "stop_key",
            &mut advice,
        );
        let review = settle_review(self.review_seconds, &mut advice);
        let monitor_gain = settle_gain(self.monitor_gain, &mut advice);

        let settings = Settings {
            trigger,
            recognition,
            translation,
            speaking: Heard::new(speaking),
            voice: settle_name("voice", self.voice, Where::Voice, &mut advice),
            microphone: settle_name(
                "microphone",
                self.microphone,
                Where::Audio,
                &mut advice,
            ),
            speaker: settle_name("speaker", self.speaker, Where::Audio, &mut advice),
            // The default model, named here and nowhere else.
            //
            // Multilingual, not `base.en`, and that is the whole reason it is
            // this one: an `.en` model has no translate token in its
            // vocabulary at all, so somebody who later chooses "translate with
            // the recogniser" would be choosing a combination their default
            // model cannot do. It is also the model the app can actually
            // fetch -- `voice2tts_models::catalogue` offers multilingual only,
            // for exactly the same reason, and a default the app cannot
            // download is a first run that ends in a shrug.
            model: self.model.unwrap_or_else(|| "base".to_owned()),
            device,
            compute,
            beam,
            threads,
            talk_key,
            clipboard_key,
            stop_key,
            review,
            monitor_gain,
            source_rules: self.source_rules.unwrap_or_default(),
            target_rules: self.target_rules.unwrap_or_default(),
        };
        (settings, advice)
    }
}

/// Turn a bare word plus two loose languages into a shape that cannot lie.
///
/// This is the whole point of the module in one function. Three fields go in,
/// any combination of which the file may contain; one value comes out, and the
/// combinations that made no sense have been refused out loud rather than
/// carried around to be misread later.
fn plan_translation(
    method: Method,
    speaking: Language,
    target: Option<Language>,
    advice: &mut Vec<Advice>,
) -> Translation {
    match method {
        Method::Off => {
            if let Some(target) = target {
                advice.push(Advice::note(
                    format!(
                        "Translation is off, so the target language {target} is not in use."
                    ),
                    Where::Translate,
                ));
            }
            Translation::Off
        }
        Method::Recogniser => {
            if let Some(target) = target {
                advice.push(Advice::note(format!(
                    "The recogniser only ever translates into English, so the target language \
                     {target} is not in use. Choose the downloaded models to reach it."
                ), Where::Translate));
            }
            if speaking == Language::English {
                advice.push(Advice::note(
                    "The recogniser is set to translate English into English, which is the same \
                     as translating nothing."
                        .to_owned(),
                    Where::Translate,
                ));
            }
            Translation::Recogniser { source: speaking }
        }
        Method::Models => match target {
            None => {
                advice.push(Advice::serious(
                    "Translating with downloaded models needs a target language and none is set. \
                     Speech will be spoken as it was said."
                        .to_owned(),
                    Where::Translate,
                ));
                Translation::Off
            }
            Some(target) if target == speaking => {
                advice.push(Advice::note(
                    format!("Both ends of the translation are {target}, so there is nothing to translate."),
                    Where::Translate,
                ));
                Translation::Off
            }
            Some(target) => Translation::Models {
                source: speaking,
                target,
            },
        },
    }
}

/// Refuse streaming when nothing can tell it that speech has started.
///
/// Streaming needs to know when a person *begins* talking. Push-to-talk only
/// ever hands over a recording that is already finished, so there is nothing
/// left to stream. 0.7 accepted the pair and logged a line nobody read, which
/// meant choosing streaming under push-to-talk changed nothing and said
/// nothing — the worst of the two available failures.
fn settle_recognition(
    asked: RecognitionMode,
    trigger: TriggerMode,
    advice: &mut Vec<Advice>,
) -> RecognitionMode {
    match asked {
        RecognitionMode::Sentence => asked,
        RecognitionMode::Streaming if trigger.detects_speech() => asked,
        RecognitionMode::Streaming => {
            advice.push(Advice::serious(
                "Streaming recognition needs to hear speech start, and push-to-talk only hands \
                 over a finished recording. Recognising whole sentences instead — turn on \
                 automatic detection to stream."
                    .to_owned(),
                Where::Recognition,
            ));
            RecognitionMode::Sentence
        }
    }
}

/// An empty name is no name, and it says so.
///
/// The window never writes `voice = ""` — it writes nothing — but a hand can,
/// and `Some("")` is the "" that 0.7 treated as "the default" in one place and
/// as "a voice called nothing" in another. Out loud rather than silently: the
/// file said something, and what it said was repaired.
fn settle_name(
    key: &str,
    asked: Option<String>,
    tab: Where,
    advice: &mut Vec<Advice>,
) -> Option<String> {
    match asked {
        Some(name) if name.trim().is_empty() => {
            advice.push(Advice::note(
                format!("`{key}` is set to an empty name in the settings file; treating it as unset."),
                tab,
            ));
            None
        }
        other => other,
    }
}

/// Pull a beam width back into range, out loud.
fn settle_beam(asked: Option<u8>, advice: &mut Vec<Advice>) -> BeamSize {
    let Some(asked) = asked else {
        return BeamSize::default();
    };
    let held = asked.clamp(1_u8, 10_u8);
    if held != asked {
        advice.push(Advice::note(
            format!(
                "A beam of {asked} is outside the useful range of 1 to 10; using {held}."
            ),
            Where::Advanced,
        ));
    }
    BeamSize::try_new(held).unwrap_or_default()
}

/// The key held to talk, when the file says nothing. `ctrl+alt+v`, as in 0.7.
fn talking() -> Hotkey {
    Hotkey::new([Modifier::Ctrl, Modifier::Alt], Key::V)
}

/// The key that speaks the clipboard, when the file says nothing.
fn clipboarding() -> Hotkey {
    Hotkey::new([Modifier::Ctrl, Modifier::Alt], Key::C)
}

/// The key that stops the voice, when the file says nothing.
fn stopping() -> Hotkey {
    Hotkey::new([Modifier::Ctrl, Modifier::Alt], Key::X)
}

/// Read one key combination, out loud when it will not do.
///
/// A hotkey that cannot be parsed becomes the default **and says so**. That is
/// the difference between this and 0.7, where a key that failed
/// canonicalisation simply never matched: the app looked exactly as though it
/// were working, and the key did nothing, for ever, with no message anywhere.
fn settle_key(
    asked: Option<&str>,
    fallback: Hotkey,
    field: &str,
    advice: &mut Vec<Advice>,
) -> Hotkey {
    let Some(asked) = asked else {
        return fallback;
    };
    match Hotkey::parse(asked) {
        Ok(combination) => combination,
        Err(why) => {
            advice.push(Advice::serious(
                format!("{field} = {asked:?} is not a key combination ({why}); using {fallback}."),
                Where::Triggers,
            ));
            fallback
        }
    }
}

/// Read a thread count, or let the app decide.
///
/// # Zero means automatic, and says so
///
/// `CTranslate2` spells "decide for me" as zero and then decides *four*,
/// whatever the machine has. This app spells it the same way and means it: the
/// settings window writes `threads = 0` and its own label says so, so zero is
/// the ordinary state of the field rather than a mistake worth a line in the
/// window.
///
/// A number outside anything a machine could run *is* worth saying, because it
/// is a typo rather than an intention.
fn settle_threads(asked: Option<u16>, advice: &mut Vec<Advice>) -> Threads {
    let Some(asked) = asked else {
        return Threads::Automatic;
    };
    if asked == 0 {
        return Threads::Automatic;
    }
    ThreadCount::try_new(asked).map_or_else(
        |_refused| {
            advice.push(Advice::note(
                format!(
                    "threads = {asked} is not a number of threads any machine \
                     could use; letting the app decide."
                ),
                Where::Advanced,
            ));
            Threads::Automatic
        },
        Threads::Exactly,
    )
}

/// Decide whether there is a review window at all, and how long it waits.
///
/// Zero is documented as *off*, not as *no timeout*. That distinction is the
/// 0.7 bug: `threading.Event.wait(0)` means wait forever, so a review dialog
/// lost behind a fullscreen game held the pipeline open until the app was
/// killed — in the one feature whose purpose is that nothing unreviewed is
/// spoken. Off is `None` here, and `None` has no `wait` to call.
fn settle_review(asked: Option<u16>, advice: &mut Vec<Advice>) -> Option<ReviewTimeout> {
    let asked = match asked {
        None | Some(0_u16) => return None,
        Some(seconds) => seconds,
    };
    let held = asked.min(600_u16);
    if held != asked {
        advice.push(Advice::note(
            format!("A review window of {asked} seconds is longer than the ten-minute maximum; using {held}."),
            Where::Advanced,
        ));
    }
    ReviewTimeout::try_new(held).ok()
}

/// Pull the monitor gain back into range, or refuse a number that is not one.
///
/// A NaN is treated as a fault rather than something to clamp: it cannot be
/// compared into range, and in 0.7 it propagated through the mixer and reached
/// the sound card as silence with nothing anywhere reporting a problem.
fn settle_gain(asked: Option<f32>, advice: &mut Vec<Advice>) -> Gain {
    let Some(asked) = asked else {
        return Gain::default();
    };
    if !asked.is_finite() {
        advice.push(Advice::serious(
            format!("A monitor gain of {asked} is not a number; using the default."),
            Where::Audio,
        ));
        return Gain::default();
    }
    let held = asked.clamp(0.0_f32, 4.0_f32);
    if !(0.0_f32..=4.0_f32).contains(&asked) {
        advice.push(Advice::note(
            format!("A monitor gain of {asked} is outside 0.0 to 4.0; using {held}."),
            Where::Audio,
        ));
    }
    Gain::try_new(held).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advice::Where;

    fn parse(toml: &str) -> (Settings, Vec<Advice>) {
        toml::from_str::<RawSettings>(toml)
            .expect("the fixture is valid TOML")
            .parse()
    }

    #[test]
    fn an_empty_file_is_a_working_configuration() {
        let (settings, advice) = parse("");
        assert!(advice.is_empty(), "defaults are not a repair: {advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Ptt);
        assert_eq!(settings.recognition(), RecognitionMode::Sentence);
        assert_eq!(settings.translation(), Translation::Off);
    }

    #[test]
    fn it_reads_what_was_written() {
        let (settings, advice) = parse(
            r#"
            trigger = "vad"
            recognition = "streaming"
            speaking = "de"
            beam = 4
            "#,
        );
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Vad);
        assert_eq!(settings.recognition(), RecognitionMode::Streaming);
        assert_eq!(settings.heard().language(), Language::German);
    }

    /// The 0.7 bug with nowhere left to live. `Event.wait(0)` means *no*
    /// timeout, so a review window lost behind a game held the pipeline open
    /// forever -- in the one feature whose purpose is that nothing unreviewed
    /// is spoken.
    #[test]
    fn review_is_off_or_bounded_and_never_forever() {
        let (off, _) = parse("review_seconds = 0");
        assert_eq!(off.review(), None, "zero means off, not wait forever");

        let (on, advice) = parse("review_seconds = 30");
        assert!(advice.is_empty(), "{advice:?}");
        assert!(on.review().is_some());
    }

    /// A value the build does not understand is repaired AND reported. Silence
    /// here is what made a corrected config indistinguishable from a correct
    /// one.
    #[test]
    fn an_unknown_value_is_repaired_and_reported() {
        let (settings, advice) = parse(r#"trigger = "telepathy""#);
        assert_eq!(
            settings.trigger(),
            TriggerMode::Ptt,
            "falls back to the default"
        );
        assert_eq!(advice.len(), 1, "exactly one piece of advice: {advice:?}");
        assert!(
            advice[0].text().contains("telepathy"),
            "{}",
            advice[0].text()
        );
        assert_eq!(advice[0].at(), Where::Triggers, "and where to fix it");
    }

    /// Streaming needs the VAD to say when speech starts. Push-to-talk hands
    /// over one finished recording, so there is nothing left to stream. 0.7
    /// accepted the pair and merely logged, which meant choosing streaming
    /// under push-to-talk changed nothing and said nothing.
    #[test]
    fn streaming_under_push_to_talk_is_refused_not_ignored() {
        let (settings, advice) = parse(
            r#"
            trigger = "ptt"
            recognition = "streaming"
            "#,
        );
        assert_eq!(settings.recognition(), RecognitionMode::Sentence);
        assert!(
            advice.iter().any(|a| a.text().contains("push-to-talk")),
            "the refusal has to be reported: {advice:?}"
        );
    }

    /// A number outside its range is pulled back, and said out loud.
    #[test]
    fn a_beam_outside_its_range_is_pulled_back() {
        let (settings, advice) = parse("beam = 99");
        assert_eq!(
            settings.beam(),
            BeamSize::try_new(10).expect("ten is legal")
        );
        assert!(!advice.is_empty(), "a silent clamp is the bug");
    }

    /// A file that says nothing about keys gets the ones 0.7 used, so an
    /// upgrade does not silently move somebody's push-to-talk key.
    #[test]
    fn the_keys_have_the_defaults_0_7_had() {
        let (settings, advice) = parse("");
        assert_eq!(settings.talk_key().to_string(), "ctrl+alt+v");
        assert_eq!(settings.clipboard_key().to_string(), "ctrl+alt+c");
        assert_eq!(settings.stop_key().to_string(), "ctrl+alt+x");
        assert!(advice.is_empty(), "{advice:?}");
    }

    #[test]
    fn a_key_that_was_asked_for_is_kept() {
        let (settings, advice) = parse("talk_key = \"f8\"");
        assert_eq!(settings.talk_key().to_string(), "f8");
        assert!(advice.is_empty(), "{advice:?}");
    }

    /// The 0.7 bug, as a test. A key that could not be read simply never
    /// matched, and the app looked exactly as though it were working.
    #[test]
    fn a_key_that_cannot_be_read_is_reported_rather_than_ignored() {
        let (settings, advice) = parse("talk_key = \"ctrl+alt\"");
        assert_eq!(settings.talk_key().to_string(), "ctrl+alt+v");
        assert_eq!(advice.len(), 1, "{advice:?}");
        assert!(advice[0].is_serious(), "a key that does nothing is serious");
        assert_eq!(advice[0].at(), Where::Triggers);
    }

    /// The M5 finding, as a test. A file that says nothing about threads must
    /// reach the app as "you decide" rather than as a number — because the
    /// number `CTranslate2` picks when nobody decides is four, on every machine
    /// it has ever run on, and on this one that halved the speed of recognition
    /// with nothing anywhere reporting it.
    #[test]
    fn saying_nothing_about_threads_lets_the_app_decide() {
        let (settings, advice) = parse("");
        assert_eq!(settings.threads(), Threads::Automatic);
        assert!(advice.is_empty(), "{advice:?}");
    }

    #[test]
    fn a_thread_count_that_was_asked_for_is_kept() {
        let (settings, advice) = parse("threads = 8");
        assert_eq!(
            settings.threads(),
            Threads::Exactly(ThreadCount::try_new(8).expect("eight is legal"))
        );
        assert!(advice.is_empty(), "{advice:?}");
    }

    /// Zero is this app's spelling of "let the app decide" — the settings
    /// window writes it and its own label says so. Repairing it out loud every
    /// time the window saves would be the app complaining about its own file.
    #[test]
    fn zero_threads_is_automatic_and_is_not_a_repair() {
        let (settings, advice) = parse("threads = 0");
        assert_eq!(settings.threads(), Threads::Automatic);
        assert!(advice.is_empty(), "{advice:?}");
    }

    /// A number no machine could run is a typo, and that IS worth saying.
    #[test]
    fn an_impossible_thread_count_is_reported() {
        let (settings, advice) = parse("threads = 9000");
        assert_eq!(settings.threads(), Threads::Automatic);
        assert_eq!(advice.len(), 1, "{advice:?}");
    }

    #[test]
    fn translating_by_models_carries_both_ends() {
        let (settings, advice) = parse(
            r#"
            translate = "models"
            speaking = "en"
            target = "ja"
            "#,
        );
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(
            settings.translation(),
            Translation::Models {
                source: Language::English,
                target: Language::Japanese
            }
        );
        assert!(settings.translation().needs_chain());
        assert_eq!(settings.heard().language(), Language::English);
    }

    /// The recogniser only ever produces English, so a target is meaningless.
    /// It is not a field on that variant, so setting one is worth a note rather
    /// than being silently carried around and ignored.
    #[test]
    fn translating_by_recogniser_has_no_target_to_ignore() {
        let (settings, advice) = parse(
            r#"
            translate = "recogniser"
            speaking = "de"
            target = "fr"
            "#,
        );
        assert_eq!(
            settings.translation(),
            Translation::Recogniser {
                source: Language::German
            }
        );
        assert!(!settings.translation().needs_chain(), "no chain is loaded");
        assert!(
            advice.iter().any(|a| a.text().contains("English")),
            "a target that cannot be reached is worth saying: {advice:?}"
        );
    }

    /// The combination 0.7 could write down and this one cannot: Whisper
    /// translating to English AND a chain translating that again.
    #[test]
    fn translating_twice_is_not_expressible() {
        for mode in ["off", "models", "recogniser"] {
            let (settings, _) = parse(&format!(
                r#"
                translate = "{mode}"
                speaking = "de"
                target = "en"
                "#
            ));
            let translation = settings.translation();
            let by_recogniser = matches!(translation, Translation::Recogniser { .. });
            assert!(
                !(by_recogniser && translation.needs_chain()),
                "{mode}: both ways at once"
            );
        }
    }

    /// The two lists are separate because translation sits between them, and a
    /// file that carries both has to come back with both.
    #[test]
    fn the_two_rule_lists_survive_the_round_trip() {
        let (settings, advice) = parse(
            r#"
            [[source_rules]]
            pattern = "alden"
            replacement = "Alden"

            [[target_rules]]
            pattern = "Piper"
            replacement = "Pyper"
            matching = "anywhere"
            enabled = false
            "#,
        );
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(settings.source_rules().len(), 1);
        assert_eq!(settings.source_rules()[0].pattern(), "alden");
        assert!(settings.source_rules()[0].enabled(), "on unless turned off");
        assert_eq!(settings.target_rules().len(), 1);
        assert!(!settings.target_rules()[0].enabled());
    }

    /// `voice = ""` is not a voice called nothing. The getters promise `None`
    /// for "no voice", and a hand-edited file must not be able to break that.
    #[test]
    fn an_empty_name_is_no_name_and_says_so() {
        let (settings, advice) = parse(
            r#"
            voice = ""
            microphone = "   "
            "#,
        );
        assert_eq!(settings.voice(), None);
        assert_eq!(settings.microphone(), None);
        assert_eq!(advice.len(), 2, "{advice:?}");
        assert!(advice[0].text().contains("voice"), "{advice:?}");
    }

    /// An unknown key is the user's typo, not ours. `deny_unknown_fields`
    /// catches it at the TOML layer rather than silently ignoring a setting
    /// somebody believes they have changed.
    #[test]
    fn a_misspelled_key_is_not_silently_ignored() {
        let bad = toml::from_str::<RawSettings>(r#"triggr = "vad""#);
        assert!(bad.is_err(), "a typo has to be visible, not absorbed");
    }

    /// Translating with models and no target is a request the app cannot
    /// honour. It falls back to speaking what was said, and says so -- the
    /// alternative is a translate mode that silently is not one.
    #[test]
    fn models_without_a_target_is_refused_not_half_done() {
        let (settings, advice) = parse(r#"translate = "models""#);
        assert_eq!(settings.translation(), Translation::Off);
        assert!(
            advice.iter().any(Advice::is_serious),
            "silently not translating is the bug: {advice:?}"
        );
    }

    /// A voice nobody has chosen is `None`, not `""`. 0.7 treated the two
    /// alike, loaded whichever voice sorted first, and left the setting
    /// pointing at the absent one.
    #[test]
    fn no_voice_chosen_is_not_an_empty_voice() {
        let (fresh, _) = parse("");
        assert_eq!(fresh.voice(), None);

        let (chosen, _) = parse(r#"voice = "en_US-amy-medium""#);
        assert_eq!(chosen.voice(), Some("en_US-amy-medium"));
    }

    /// NaN cannot be clamped into range, so it is refused rather than repaired.
    /// In 0.7 it reached the mixer and the card played silence.
    #[test]
    fn a_gain_that_is_not_a_number_is_refused() {
        let (settings, advice) = parse("monitor_gain = nan");
        assert_eq!(settings.monitor_gain(), Gain::default());
        assert!(
            advice.iter().any(Advice::is_serious),
            "silence with no explanation is the bug: {advice:?}"
        );
    }

    /// Every repair names somewhere to go. A repair the user cannot find is a
    /// repair they cannot undo.
    #[test]
    fn every_repair_names_a_place_to_fix_it() {
        let (_, advice) = parse(
            r#"
            trigger = "telepathy"
            recognition = "clairvoyance"
            speaking = "xx"
            translate = "osmosis"
            device = "quantum"
            compute = "vibes"
            beam = 99
            review_seconds = 9000
            monitor_gain = 12.0
            "#,
        );
        assert_eq!(advice.len(), 9, "one per damaged field: {advice:?}");
        for one in &advice {
            assert!(!one.text().is_empty(), "{one:?}");
            assert!(
                one.to_string().ends_with(')'),
                "the location has to reach the sentence: {one}"
            );
        }
    }
}
