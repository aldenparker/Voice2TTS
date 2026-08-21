//! What each subcommand actually does.
//!
//! Every one of these follows the same shape, and it is the shape the whole
//! rewrite is about:
//!
//! 1. read the settings, and **show** whatever was repaired
//! 2. work out the plan, and **show** whatever is wrong with it
//! 3. do the thing
//!
//! Step 2 is not a formality. `voice2tts say` with a German voice and English
//! text will produce audio, and it will be wrong, and the only difference
//! between this and 0.7 is that here it says so first.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use voice2tts_audio::devices::Chosen;
use voice2tts_audio::{resample, wav};
use voice2tts_core::advice::Advice;
use voice2tts_core::endpoint::Endpointing;
use voice2tts_core::language::Language;
use voice2tts_core::modes::{RecognitionMode, WhisperTask};
use voice2tts_core::pcm::SampleRate;
use voice2tts_core::plan::{self, Plan, Speakable, Voice};
use voice2tts_core::settings::{Settings, Translation};
use voice2tts_core::substitutions::Substituter;
use voice2tts_models::recognise::{Recogniser, Transcript};
use voice2tts_models::runtime::{self, Onnx};
use voice2tts_models::synth::Synthesiser;
use voice2tts_models::voices::Catalogue;

use crate::configuration;
use crate::paths::Places;
use crate::report;

/// Anything a subcommand can fail with.
///
/// One enum, because the binary's job when any of these happens is identical:
/// print it and exit non-zero. The *modules* each keep their own error type;
/// this is the boundary where they stop being distinguishable.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub(crate) enum Fault {
    /// The settings could not be read.
    #[error(transparent)]
    Settings(#[from] configuration::SettingsFault),
    /// ONNX Runtime could not be loaded.
    #[error(transparent)]
    Onnx(#[from] voice2tts_models::runtime::OnnxFault),
    /// A voice would not load or would not speak.
    #[error(transparent)]
    Synth(#[from] voice2tts_models::synth::SynthFault),
    /// The recognition model would not load, or failed.
    #[error(transparent)]
    Recognise(#[from] voice2tts_models::recognise::RecogniseFault),
    /// A WAV file could not be read or written.
    #[error(transparent)]
    Wav(#[from] voice2tts_audio::wav::WavFault),
    /// Audio could not be converted to the rate something needed.
    #[error(transparent)]
    Resample(#[from] voice2tts_audio::resample::ResampleFault),
    /// A translation model would not load, or failed.
    #[error(transparent)]
    Translate(#[from] voice2tts_models::translate::TranslateFault),
    /// Voice detection would not load.
    #[error(transparent)]
    Vad(#[from] voice2tts_models::vad::VadFault),
    /// Something could not be downloaded, or arrived wrong.
    #[error(transparent)]
    Fetch(#[from] voice2tts_models::fetch::FetchFault),
    /// The settings name a voice that is not installed, or none at all.
    #[error(
        "{what}. Run `voice2tts voices` to see what is installed, or pass \
         --voice to choose one for this run."
    )]
    NoVoice {
        /// Which of the two it is, in a sentence.
        what: String,
    },
}

/// Show every repair and every problem, in one place and one format.
///
/// Called before the work rather than after it. Advice that arrives after the
/// far end has already heard the wrong thing is a post-mortem, not a warning.
fn announce(advice: &[Advice]) {
    for one in advice {
        let tag = if one.is_serious() { "problem" } else { "note" };
        report::problem(&format!("{tag}: {one}"));
    }
}

/// Read the settings and say what was repaired.
fn settings_of(places: &Places) -> Result<Settings, Fault> {
    let (settings, advice) = configuration::load(&places.settings())?;
    announce(&advice);
    Ok(settings)
}

/// `voice2tts voices` — what is installed, and whether each one actually works.
///
/// **Proved, not present.** Every voice listed here has had a session built
/// from its weights, which is the difference between this and the four 0.7
/// checks that asked whether a file existed.
///
/// # Errors
///
/// [`Fault`] when the settings cannot be read or ONNX Runtime will not load.
pub(crate) fn voices(places: &Places) -> Result<(), Fault> {
    let settings = settings_of(places)?;
    let runtime = Onnx::load(Some(places.root()))?;
    let (catalogue, advice) = Catalogue::scan(&places.voices());
    announce(&advice);

    if catalogue.installed().is_empty() {
        report::line("No voices are installed.");
        report::line(&format!(
            "Put a Piper voice in {}",
            places.voices().display()
        ));
        return Ok(());
    }

    for installed in catalogue.installed() {
        let chosen = if settings.voice() == Some(installed.key()) {
            "*"
        } else {
            " "
        };
        let language = installed
            .config()
            .speaks()
            .map_or_else(|| "unknown language".to_owned(), |l| l.to_string());
        let works = match voice2tts_models::synth::prove(installed, runtime) {
            Speakable::Yes => "ok".to_owned(),
            Speakable::No(why) => format!("WILL NOT LOAD: {why}"),
        };
        report::line(&format!(
            "{chosen} {:<32} {:<12} {} Hz  {works}",
            installed.key(),
            language,
            installed.config().rate()
        ));
    }
    Ok(())
}

/// `voice2tts models` — what recognition models are here, and what can be had.
///
/// With a key, fetches that one. Every file is checksummed against the copy
/// that was downloaded and run, so a truncated download is refused rather than
/// left to fail much later — see [`voice2tts_models::catalogue`].
///
/// # Errors
///
/// [`Fault`] when a download fails or arrives with the wrong checksum, or when
/// the key is not one we offer.
pub(crate) fn models(places: &Places, wanted: Option<String>) -> Result<(), Fault> {
    use voice2tts_models::catalogue;

    let settings = settings_of(places)?;

    if let Some(key) = wanted {
        let Some(offered) = catalogue::offered(&key) else {
            let names: Vec<&str> = catalogue::OFFERED
                .iter()
                .map(catalogue::Offered::key)
                .collect();
            return Err(Fault::NoVoice {
                what: format!(
                    "{key:?} is not a model this build offers. Offered: {}",
                    names.join(", ")
                ),
            });
        };
        report::line(&format!(
            "Fetching {} — about {} MB...",
            offered.key(),
            offered.megabytes()
        ));
        let into = offered.fetch(&places.models())?;
        report::line(&format!("{}", into.display()));
        report::line(&format!(
            "Put `model = \"{}\"` in {} to use it.",
            offered.key(),
            places.settings().display()
        ));
        return Ok(());
    }

    report::line("Installed:");
    match std::fs::read_dir(places.models()) {
        Ok(found) => {
            let mut any = false;
            for entry in found.filter_map(Result::ok) {
                let name = entry.file_name().to_string_lossy().into_owned();
                // Proved by asking the plan what it makes of the name, which is
                // the same answer the settings window gives. A directory that
                // is not a model still shows, because a user who put it there
                // needs to see that it is being seen.
                let described = plan::Recogniser::from_name(&name);
                let mark = if settings.model() == name { "*" } else { " " };
                report::line(&format!(
                    "{mark} {:<16} {:?}, {:?}",
                    name,
                    described.grade(),
                    described.understands()
                ));
                any = true;
            }
            if !any {
                report::line("  (none)");
            }
        }
        Err(why) => report::line(&format!(
            "  {} cannot be read: {why}",
            places.models().display()
        )),
    }

    report::line("");
    report::line("Available:");
    for offered in catalogue::OFFERED {
        report::line(&format!(
            "  {:<16} {:>5} MB   {:?}",
            offered.key(),
            offered.megabytes(),
            offered.grade()
        ));
    }
    report::line("");
    report::line("`voice2tts models <key>` fetches one.");
    Ok(())
}

/// `voice2tts pairs` — what translation models are here, and what can be had.
///
/// With `<source> <target>`, installs that pair. The published manifest carries
/// a checksum for every archive, so a truncated download is refused rather than
/// left half-extracted — which 0.7's `is_usable` would have called installed.
///
/// # Errors
///
/// [`Fault`] when the manifest cannot be fetched, or the download fails, or the
/// pair is not one that is published.
pub(crate) fn pairs(
    places: &Places,
    wanted: Option<(String, String)>,
) -> Result<(), Fault> {
    use voice2tts_models::translate;

    if let Some((source, target)) = wanted {
        let published = translate::published()?;
        let Some(found) = published
            .iter()
            .find(|one| one.source == source && one.target == target)
        else {
            let names: Vec<String> = published
                .iter()
                .map(|one| format!("{}_{}", one.source, one.target))
                .collect();
            return Err(Fault::NoVoice {
                what: format!(
                    "{source}_{target} is not published. Available: {}",
                    names.join(", ")
                ),
            });
        };
        report::line(&format!(
            "Fetching {source}_{target} — about {} MB, from {} under {}...",
            found.bytes / 1_000_000,
            found.origin,
            found.licence
        ));
        let into = translate::install(found, &places.translations())?;
        report::line(&format!("{}", into.display()));
        return Ok(());
    }

    report::line("Installed:");
    let here = translate::installed(&places.translations());
    if here.is_empty() {
        report::line("  (none)");
    }
    for one in &here {
        report::line(&format!(
            "  {} — {} to {}",
            one.hop(),
            one.hop().source(),
            one.hop().target()
        ));
    }

    report::line("");
    match translate::published() {
        Ok(published) => {
            report::line("Available:");
            for one in &published {
                let already = here.iter().any(|got| {
                    got.hop().to_string() == format!("{}_{}", one.source, one.target)
                });
                report::line(&format!(
                    "{} {}_{:<3} {:>4} MB   {}",
                    if already { "*" } else { " " },
                    one.source,
                    one.target,
                    one.bytes / 1_000_000,
                    one.licence
                ));
            }
            report::line("");
            report::line("`voice2tts pairs <source> <target>` installs one.");
        }
        // Not being able to reach the manifest is not a failure of the
        // command: what is installed is still worth showing, and somebody
        // offline needs to see it rather than an error about a network.
        Err(why) => report::line(&format!("Available: cannot be listed ({why})")),
    }
    Ok(())
}

/// `voice2tts devices` — what is here to listen to and speak into.
///
/// Names are printed exactly as the system reports them, because that is what
/// the settings file has to contain. Device resolution is deliberately exact —
/// see [`voice2tts_audio::devices`] for what 0.7's substring fallback cost — so
/// a name that has been retyped from memory will not do.
///
/// # Errors
///
/// [`Fault`] when the settings cannot be read. A machine with no devices at all
/// is reported rather than returned: that is a fact about the machine, not a
/// failure of the command.
pub(crate) fn devices(places: &Places) -> Result<(), Fault> {
    use voice2tts_audio::devices::{Devices, Direction};

    let settings = settings_of(places)?;
    for (direction, chosen) in [
        (Direction::Input, settings.microphone()),
        (Direction::Output, settings.speaker()),
    ] {
        report::line(&format!("{direction}:"));
        match Devices::list(direction) {
            Ok(present) => {
                for one in present.present() {
                    let mark = if chosen == Some(one.name()) {
                        "*"
                    } else if chosen.is_none() && one.is_default() {
                        "~"
                    } else {
                        " "
                    };
                    report::line(&format!("{mark} {}", one.name()));
                }
            }
            Err(why) => report::line(&format!("  {why}")),
        }
    }
    report::line("");
    report::line("* is chosen in the settings; ~ is the system default.");
    Ok(())
}

/// `voice2tts setup` — fetch the pieces the binary cannot carry itself.
///
/// Only ONNX Runtime today. It is not in the binary because it *cannot* be:
/// `ort` and `CTranslate2` cannot both be linked statically, which is why the
/// library is opened at runtime, which is why there has to be a library to
/// open. The installer will carry it; this is for a build from source and for
/// a machine where the installer's copy went missing.
///
/// Running it twice is free: anything already correct is left alone.
///
/// # Errors
///
/// [`Fault`] when a download fails or arrives with the wrong checksum.
pub(crate) fn setup(places: &Places) -> Result<(), Fault> {
    report::line("Fetching what this build needs and cannot carry...");
    let library = runtime::fetch(places.root())?;
    report::line(&format!("ONNX Runtime: {}", library.display()));

    // Loaded rather than merely downloaded. "The file is there" is the claim
    // 0.7 made four times and it was wrong four times.
    let runtime = Onnx::load(Some(places.root()))?;
    report::line("ONNX Runtime loads.");

    let listener = voice2tts_models::vad::fetch(places.root())?;
    let _proved = voice2tts_models::vad::Silero::load(&listener, runtime)?;
    report::line(&format!("Voice detection: {}", listener.display()));
    report::line("");
    report::line(&format!(
        "Put Piper voices in {} — a `<key>.onnx` and its `<key>.onnx.json`.",
        places.voices().display()
    ));
    report::line(&format!(
        "Put converted Whisper models in {}, one directory each.",
        places.models().display()
    ));
    Ok(())
}

/// `voice2tts run` — the whole thing, with no window.
///
/// Speak into the microphone; hear it come out of the chosen device. The four
/// stages report on one channel, and this prints that channel — which is the
/// same stream the settings window will render in M6, so the two cannot come to
/// disagree about what happened.
///
/// # Errors
///
/// [`Fault`] when something needed to start is not there. Once it is running,
/// a device going away is recovered from and reported rather than returned:
/// see [`voice2tts_engine::stages`].
pub(crate) fn run(
    places: &Places,
    seconds: Option<u64>,
    say_first: Option<String>,
) -> Result<(), Fault> {
    use voice2tts_engine::events::Source;
    use voice2tts_engine::link::Waited;
    use voice2tts_engine::session::Session;
    use voice2tts_engine::stages::{Composing, Listening, Recognising, Speaking};

    let settings = settings_of(places)?;
    let runtime = Onnx::load(Some(places.root()))?;

    // Everything is proved before a thread starts. A graph that comes up and
    // then reports that it has no voice is a graph somebody has to stop again.
    let (catalogue, advice) = Catalogue::scan(&places.voices());
    announce(&advice);
    let Some(key) = settings.voice() else {
        return Err(Fault::NoVoice {
            what: "No voice is chosen".to_owned(),
        });
    };
    let Some(voice) = catalogue.find(key) else {
        return Err(Fault::NoVoice {
            what: format!("The voice {key:?} is not installed"),
        });
    };

    let plan = build_plan(places, &settings, runtime, None);
    for line in plan.describe() {
        report::line(&line);
    }
    announce(plan.advice());

    let (device, gpu_advice) = runtime::choose_device(settings.device(), cuda_is_usable());
    if let Some(one) = gpu_advice {
        announce(std::slice::from_ref(&one));
    }

    // Loaded from the route the plan chose, so the chain and the plan cannot
    // disagree about what is going to happen. `None` when nothing is being
    // translated, or when the recogniser is doing it.
    let chain = match plan.route() {
        Some(route) => Some(voice2tts_models::translate::Chain::load(
            route,
            &places.translations(),
            device,
            settings.threads(),
        )?),
        None => None,
    };

    let (source_rules, source_advice) = Substituter::compile(settings.source_rules());
    let (target_rules, target_advice) = Substituter::compile(settings.target_rules());
    announce(&source_advice);
    announce(&target_advice);

    let session = Session::builder()
        .listening(Listening::new(
            Chosen::from_setting(settings.microphone()),
            Endpointing::default(),
            places.root().join("silero_vad.onnx"),
            runtime,
        ))
        .recognising(
            Recognising::builder()
                .model(places.model(settings.model()))
                .device(device)
                .compute(settings.compute())
                .language(settings.heard())
                .task(task_for(&settings))
                .beam(settings.beam())
                .threads(settings.threads())
                .build(),
        )
        .composing(Composing::new(
            source_rules,
            target_rules,
            chain,
            plan.spoken(),
        ))
        .speaking(Speaking::new(
            voice.clone(),
            Chosen::from_setting(settings.speaker()),
            settings.monitor_gain(),
            runtime,
        ))
        // The recognition mode changes the shape of the graph rather than a
        // flag inside it. `Settings::parse` has already refused streaming under
        // push-to-talk, so this is a choice that has been checked.
        .maybe_overlapping(match settings.recognition() {
            RecognitionMode::Sentence => None,
            RecognitionMode::Streaming => {
                Some(voice2tts_core::streaming::Streaming::default())
            }
        })
        .build();

    let running = session.start();
    report::line("Running. Speak into the microphone; press Ctrl+C to stop.");

    // Typed text joins the graph where recognised speech does, so this proves
    // composing, synthesis and playback without somebody having to talk.
    if let Some(words) = say_first
        && let Err(back) = running.say(&words, settings.heard(), Source::Typed)
    {
        report::problem(&format!("the engine was busy; {back:?} was not said"));
    }

    // A deadline rather than a signal handler, for now. Ctrl+C ends the process
    // and `Running`'s `Drop` stops the stages either way; `--for` is what makes
    // this testable without somebody sitting at a keyboard.
    //
    // Waited rather than blocking: a session with nothing to report would
    // otherwise never notice that its time was up.
    let until = seconds.map(Duration::from_secs);
    let started = Instant::now();
    loop {
        match running.news_within(Duration::from_millis(200)) {
            Waited::Got(news) => report::line(&news.to_string()),
            Waited::Closed => break,
            Waited::Nothing => {}
        }
        if let Some(deadline) = until
            && started.elapsed() >= deadline
        {
            break;
        }
    }
    running.stop();
    Ok(())
}

/// `voice2tts plan` — what the app would do with the current settings.
///
/// The same [`Plan`] the settings window renders and the bug report carries.
/// One value, three readers, which is why they can no longer disagree.
///
/// # Errors
///
/// [`Fault`] when the settings cannot be read or ONNX Runtime will not load.
pub(crate) fn show_plan(places: &Places) -> Result<(), Fault> {
    let settings = settings_of(places)?;
    let runtime = Onnx::load(Some(places.root()))?;
    let plan = build_plan(places, &settings, runtime, None);
    for line in plan.describe() {
        report::line(&line);
    }
    Ok(())
}

/// `voice2tts transcribe <file>` — recognise a WAV.
///
/// # Errors
///
/// [`Fault`] when the file, the model, or the audio conversion fails.
pub(crate) fn transcribe(
    places: &Places,
    file: &Path,
    model: Option<PathBuf>,
) -> Result<(), Fault> {
    let settings = settings_of(places)?;

    let heard = wav::read(file)?;
    tracing::info!(
        file = %file.display(),
        seconds = heard.duration().as_secs_f32(),
        rate = heard.rate().into_inner(),
        "read"
    );

    let directory = model.unwrap_or_else(|| places.model(settings.model()));
    let (device, gpu_advice) = runtime::choose_device(settings.device(), cuda_is_usable());
    if let Some(one) = gpu_advice {
        announce(std::slice::from_ref(&one));
    }
    let recogniser =
        Recogniser::load(&directory, device, settings.compute(), settings.threads())?;

    // Converted here rather than inside the recogniser. The recogniser refuses
    // audio at the wrong rate, which is what makes a stage that lost track of
    // its rate a loud failure instead of a voice at half speed.
    let at_rate = resample::to(&heard, recogniser.rate())?;

    let task = task_for(&settings);
    let transcript = recogniser.hear(&at_rate, settings.heard(), task, settings.beam())?;
    match &transcript {
        Transcript::Words(text) => report::line(text),
        // Not silence, and not an empty line either: 0.7 returned `""` for
        // three different situations and the caller could act on none of them.
        Transcript::TooShort(_) | Transcript::Silence => {
            report::problem(&transcript.describe());
        }
    }
    Ok(())
}

/// `voice2tts say <text> --out <file>` — synthesise to a WAV.
///
/// # Errors
///
/// [`Fault`] when no usable voice is chosen, or synthesis fails.
pub(crate) fn say(
    places: &Places,
    text: &str,
    out: &Path,
    voice: Option<String>,
    rate: Option<SampleRate>,
) -> Result<(), Fault> {
    let settings = settings_of(places)?;
    let runtime = Onnx::load(Some(places.root()))?;
    let (catalogue, advice) = Catalogue::scan(&places.voices());
    announce(&advice);

    let wanted = voice.or_else(|| settings.voice().map(str::to_owned));
    let Some(key) = wanted else {
        return Err(Fault::NoVoice {
            what: "No voice is chosen".to_owned(),
        });
    };
    let Some(installed) = catalogue.find(&key) else {
        return Err(Fault::NoVoice {
            what: format!("The voice {key:?} is not installed"),
        });
    };

    // The plan before the work, so "this voice speaks German and your text is
    // English" is said before the audio is made rather than after it is heard.
    let plan = build_plan(places, &settings, runtime, Some(&key));
    announce(plan.advice());

    let mut synth = Synthesiser::load(installed, runtime)?;
    let spoken = synth.speak(text)?;

    let written = match rate {
        Some(asked) => resample::to(&spoken, asked)?,
        None => spoken,
    };
    wav::write(out, &written)?;
    report::line(&format!(
        "{} — {:.2} s at {} Hz, spoken by {key}",
        out.display(),
        written.duration().as_secs_f32(),
        written.rate()
    ));
    Ok(())
}

/// Build the plan, filling in the three things `core` cannot look up.
///
/// The voice library it is given holds the chosen voice — proved by loading —
/// and any candidate replacement in the language that will actually be spoken.
/// Every other installed voice is left out on purpose: suggesting one we have
/// not loaded is exactly the "present means working" claim this app stopped
/// making.
fn build_plan(
    places: &Places,
    settings: &Settings,
    runtime: Onnx,
    override_voice: Option<&str>,
) -> Plan {
    let (catalogue, _advice) = Catalogue::scan(&places.voices());
    let recogniser = plan::Recogniser::from_name(settings.model());

    let chosen = override_voice.or_else(|| settings.voice());
    let mut library = Vec::new();
    if let Some(key) = chosen
        && let Some(installed) = catalogue.find(key)
    {
        library.push(Voice::new(
            key,
            installed.config().speaks(),
            voice2tts_models::synth::prove(installed, runtime),
        ));
    }

    // A replacement is only worth naming if it works, so it is proved too —
    // one voice, not the whole library, because that is all the plan needs.
    let wanted = wanted_language(settings);
    if let Some(candidate) = catalogue
        .speaking(wanted)
        .into_iter()
        .find(|installed| Some(installed.key()) != chosen)
    {
        library.push(Voice::new(
            candidate.key(),
            candidate.config().speaks(),
            voice2tts_models::synth::prove(candidate, runtime),
        ));
    }

    // The route is worked out from what is actually installed, by `core`, from
    // a list `models` supplied. That is the layering rule: 0.7's `route`
    // imported the translation catalogue, which is why its tests needed models
    // on disk.
    let route = match settings.translation() {
        Translation::Models { source, target } => plan::route(
            &voice2tts_models::translate::hops(&places.translations()),
            source,
            target,
            Language::English,
        ),
        Translation::Off | Translation::Recogniser { .. } => None,
    };

    plan::with_voice(settings, &recogniser, &library, route, override_voice)
}

/// The language the voice will have to pronounce, before the plan is built.
///
/// A small duplicate of what [`plan::build`] works out for itself — it exists
/// only to pick which candidate voice to prove, and proving one is the thing
/// that has to happen *before* the plan.
const fn wanted_language(settings: &Settings) -> Language {
    use voice2tts_core::settings::Translation;
    match settings.translation() {
        Translation::Off => settings.heard().language(),
        Translation::Recogniser { .. } => Language::English,
        Translation::Models { target, .. } => target,
    }
}

/// Which task the recogniser is asked for.
const fn task_for(settings: &Settings) -> WhisperTask {
    use voice2tts_core::settings::Translation;
    match settings.translation() {
        Translation::Recogniser { .. } => WhisperTask::Translate,
        Translation::Off | Translation::Models { .. } => WhisperTask::Transcribe,
    }
}

/// Whether CUDA's runtime libraries can actually be loaded.
///
/// Not "does this machine have an NVIDIA card". The only question that matters
/// is whether `CTranslate2` can open cuBLAS and cuDNN, and the only honest way
/// to answer it is to try — which is what happens when a model is loaded on
/// `Device::CUDA`.
///
/// Compiled without the `cuda` feature there is nothing to load, so the answer
/// is a flat no and the binary runs on the processor. That is the whole
/// packaging decision: one build, both outcomes.
const fn cuda_is_usable() -> bool {
    cfg!(feature = "cuda")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fault a user sees has to name the way out. "No voice is chosen" on its
    /// own leaves somebody with a working install and nowhere to go.
    #[test]
    fn a_missing_voice_names_the_way_out() {
        let fault = Fault::NoVoice {
            what: "No voice is chosen".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("voice2tts voices"), "{said}");
        assert!(said.contains("--voice"), "{said}");
    }

    /// Every fault the binary prints has to be a sentence, not a debug dump.
    #[test]
    fn faults_read_as_sentences() {
        let fault = Fault::NoVoice {
            what: "The voice \"en_amy\" is not installed".to_owned(),
        };
        assert!(fault.to_string().starts_with("The voice"), "{fault}");
    }
}
