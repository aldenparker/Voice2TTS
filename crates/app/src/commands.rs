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

use voice2tts_audio::{resample, wav};
use voice2tts_core::advice::Advice;
use voice2tts_core::pcm::SampleRate;
use voice2tts_core::plan::{self, Speakable};
use voice2tts_core::settings::Settings;
use voice2tts_models::recognise::{Recogniser, Transcript};
use voice2tts_models::synth::Synthesiser;
use voice2tts_models::voices::Catalogue;

use crate::report;
use voice2tts_engine::assemble;
use voice2tts_engine::configuration;
use voice2tts_engine::places::Places;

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
    /// The graph could not be built from these settings.
    #[error(transparent)]
    Start(#[from] voice2tts_engine::assemble::StartFault),
    /// The window could not be opened.
    #[error(transparent)]
    Window(#[from] voice2tts_ui::UiFault),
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
    Fetch(#[from] voice2tts_fetch::fetch::FetchFault),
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
///
/// espeak's dictionaries are *not* pointed at here any more: that ride-along
/// belongs to [`assemble::boot`], beside the runtime load, and every command
/// that can speak calls it.
fn settings_of(places: &Places) -> Result<Settings, Fault> {
    let (_raw, settings, advice) = configuration::read(&places.settings())?;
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
pub(crate) fn voices(places: &Places, wanted: Option<String>) -> Result<(), Fault> {
    if let Some(key) = wanted {
        return get_voice(places, &key);
    }
    let settings = settings_of(places)?;
    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;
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

    // What can be had, the same way `models` and `pairs` list theirs. A
    // download nobody can discover is a download nobody uses.
    report::line("");
    offer_voices();
    Ok(())
}

/// `voice2tts models` — what recognition models are here, and what can be had.
///
/// With a key, fetches that one. Every file is checksummed against the copy
/// that was downloaded and run, so a truncated download is refused rather than
/// left to fail much later — see [`voice2tts_fetch::catalogue`].
///
/// # Errors
///
/// [`Fault`] when a download fails or arrives with the wrong checksum, or when
/// the key is not one we offer.
pub(crate) fn models(places: &Places, wanted: Option<String>) -> Result<(), Fault> {
    use voice2tts_fetch::catalogue;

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
    let library = voice2tts_fetch::runtime::fetch(places.root())?;
    report::line(&format!("ONNX Runtime: {}", library.display()));

    // Loaded rather than merely downloaded. "The file is there" is the claim
    // 0.7 made four times and it was wrong four times.
    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;
    report::line("ONNX Runtime loads.");

    let listener = voice2tts_fetch::vad::fetch(places.root())?;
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

    let settings = settings_of(places)?;
    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;

    // The plan first, and shown. Everything after this point was decided by
    // something the person can read on the screen above it.
    let (plan, scan_advice) = assemble::plan_for(places, &settings, runtime, None);
    for line in plan.describe() {
        report::line(&line);
    }
    announce(plan.advice());
    announce(&scan_advice);

    // Built by the engine, not here. The settings window builds a session the
    // same way from the same function, which is what stops the two of them
    // coming to disagree about what the app is doing -- 0.7's actual disease.
    let (session, advice) = assemble::session_for(places, &settings, &plan, runtime)?;
    announce(&advice);

    let running = session.start();
    report::line("Running. Speak into the microphone; press Ctrl+C to stop.");

    // Typed text joins the graph where recognised speech does, so this proves
    // composing, synthesis and playback without somebody having to talk.
    if let Some(words) = say_first
        && let Err(back) = running.say(&words, settings.heard(), Source::Typed)
    {
        report::problem(&format!("the engine was busy; \"{back}\" was not said"));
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
    // What the stages said while stopping -- the review reporting the
    // utterance that was on screen, most importantly -- arrives after the
    // loop above stops reading, so it is printed from here.
    for last in running.stop() {
        report::line(&last.to_string());
    }
    Ok(())
}

/// `voice2tts plan` — what the app would do with the current settings.
///
/// The same [`voice2tts_core::plan::Plan`] the settings window renders and the
/// bug report carries.
/// One value, three readers, which is why they can no longer disagree.
///
/// # Errors
///
/// [`Fault`] when the settings cannot be read or ONNX Runtime will not load.
pub(crate) fn show_plan(places: &Places) -> Result<(), Fault> {
    let settings = settings_of(places)?;
    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;
    let (plan, scan_advice) = assemble::plan_for(places, &settings, runtime, None);
    for line in plan.describe() {
        report::line(&line);
    }
    announce(&scan_advice);
    Ok(())
}

/// `voice2tts voices <key>` — fetch one and prove it speaks.
///
/// Proved, not merely downloaded. The config that comes with a Piper voice has
/// no published digest worth checking — see [`voice2tts_fetch::library`] — so
/// the thing that verifies it is loading the voice, and that happens here,
/// before anybody is told it worked.
fn get_voice(places: &Places, key: &str) -> Result<(), Fault> {
    let Some(offered) = voice2tts_fetch::library::offered(key) else {
        report::problem(&format!("{key:?} is not a voice this build offers."));
        report::line("");
        offer_voices();
        return Ok(());
    };

    report::line(&format!(
        "Fetching {key} — about {} MB.",
        offered.megabytes()
    ));
    let model = offered.fetch(&places.voices())?;

    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;
    let (catalogue, advice) = Catalogue::scan(&places.voices());
    announce(&advice);
    let Some(installed) = catalogue.find(key) else {
        return Err(Fault::NoVoice {
            what: format!(
                "{key} downloaded to {} and then would not scan",
                model.display()
            ),
        });
    };
    let mut synth = Synthesiser::load(installed, runtime)?;
    let _proved = synth.speak("Ready.")?;

    report::line(&format!("{key} is installed and speaks."));
    Ok(())
}

/// Every voice on offer, for somebody who asked for one that is not.
fn offer_voices() {
    report::line("Available — fetch one with `voice2tts voices <key>`:");
    for one in voice2tts_fetch::library::OFFERED {
        report::line(&format!(
            "  {:<28} {:<12} {} MB",
            one.key(),
            one.speaks().name(),
            one.megabytes()
        ));
    }
}

/// `voice2tts cuda` — say whether the graphics card can be used, and fetch
/// NVIDIA's runtime libraries if it cannot.
///
/// # Why this asks first
///
/// Because it is 1.3 GB, and because the answer is often that nothing needs
/// doing: a machine with the CUDA toolkit or a recent driver already has these
/// libraries, and downloading a second copy beside the binary would be a
/// gigabyte spent on nothing.
///
/// # Errors
///
/// [`Fault`] when the download or the extraction fails. A build with no CUDA
/// in it is not an error — it prints a line and stops.
pub(crate) fn cuda(fetch: bool) -> Result<(), Fault> {
    use voice2tts_fetch::cuda::{MEGABYTES, fetch as fetch_cuda};
    use voice2tts_models::cuda::{self, Usable};

    let found = cuda::usable();
    match *found {
        Usable::Yes => {
            report::line(
                "The graphics card can be used: the CUDA runtime libraries opened.",
            );
            return Ok(());
        }
        Usable::NotBuiltIn => {
            report::line(
                "This build has no CUDA in it, so there is nothing to fetch and \
                 nothing missing. Recognition runs on the processor.",
            );
            return Ok(());
        }
        Usable::Missing { .. } => {}
    }

    // `describe` names the exact files, which is the part somebody can act on.
    if let Some(line) = found.describe() {
        report::problem(&line);
    }
    if !fetch {
        report::line("");
        report::line(&format!(
            "Run `voice2tts cuda --get` to fetch them from NVIDIA — about {MEGABYTES} MB."
        ));
        return Ok(());
    }

    // Beside the binary, because that is where the loader looks first. A
    // portable copy therefore carries its own CUDA and an installed one puts it
    // in the install directory, which is the right answer in both cases.
    let beside = std::env::current_exe()
        .ok()
        .and_then(|binary| binary.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));

    report::line(&format!(
        "Fetching NVIDIA's runtime libraries into {} — about {} MB. This takes a while.",
        beside.display(),
        MEGABYTES
    ));
    let written = fetch_cuda(&beside)?;
    report::line(&format!("{} libraries installed.", written.len()));
    report::line("Start Voice2TTS again; it asks the loader at startup.");
    Ok(())
}

/// `voice2tts update` — see whether there is a newer release, and fetch it.
///
/// Fetched, **never run**. This app does not elevate anything on its own: an
/// unsigned program that downloads an executable and runs it with
/// administrator rights is indistinguishable from malware if it does so without
/// being asked. It says where the file is; opening it is the user's move.
///
/// # Errors
///
/// [`Fault`] when a release was offered and could not be downloaded. Being
/// offline is not an error — it is [`voice2tts_fetch::update::Update::Unknown`]
/// and prints as a line.
pub(crate) fn update(places: &Places, fetch: bool) -> Result<(), Fault> {
    use voice2tts_fetch::update::{self, Update};

    let running = match voice2tts_core::version::Version::running() {
        Ok(running) => running,
        Err(why) => {
            report::problem(&why.to_string());
            return Ok(());
        }
    };
    report::line(&format!("Running {running}."));

    // Which package this machine takes is decided here, once, and handed down
    // -- see `update::Platform`.
    let found = update::check(running, &update::Platform::here());
    report::line(&found.describe());

    let Update::Ready(release) = found else {
        return Ok(());
    };
    if !fetch {
        report::line("Run `voice2tts update --get` to download it.");
        return Ok(());
    }

    let to = release.fetch(places.root())?;
    report::line(&format!("Downloaded and verified: {}", to.display()));
    report::line(&format!(
        "Nothing has been installed. {}",
        release.install_hint(&to)
    ));
    Ok(())
}

/// `voice2tts window` — open the settings window, which is also what a double
/// click does.
///
/// Everything the window shows comes from the same functions the subcommands
/// use. That is the point of `voice2tts_engine::assemble`: the terminal and the
/// window cannot come to disagree about what the app is doing, because there is
/// only one thing to ask.
///
/// # Errors
///
/// [`Fault`] when the settings cannot be read, the runtime will not load, or
/// the platform will not give us a window.
pub(crate) fn window(places: &Places, hidden: voice2tts_ui::Hidden) -> Result<(), Fault> {
    match voice2tts_ui::run(places.clone(), hidden) {
        Ok(()) => Ok(()),
        // Not an error: starting the app twice is something people do by
        // accident all day, and an error for it would be rude. It says where
        // the first copy is and stops.
        Err(why @ voice2tts_ui::UiFault::AlreadyRunning) => {
            report::line(&why.to_string());
            Ok(())
        }
        Err(why) => Err(Fault::from(why)),
    }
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
    let (device, gpu_advice) = assemble::device_for(&settings);
    if let Some(one) = gpu_advice {
        announce(std::slice::from_ref(&one));
    }
    let recogniser =
        Recogniser::load(&directory, device, settings.compute(), settings.threads())?;

    // Converted here rather than inside the recogniser. The recogniser refuses
    // audio at the wrong rate, which is what makes a stage that lost track of
    // its rate a loud failure instead of a voice at half speed.
    let at_rate = resample::to(&heard, recogniser.rate())?;

    let task = settings.translation().task();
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
    let (runtime, boot_advice) = assemble::boot(places);
    announce(&boot_advice);
    let runtime = runtime?;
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
    let (plan, scan_advice) = assemble::plan_for(places, &settings, runtime, Some(&key));
    announce(plan.advice());
    announce(&scan_advice);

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
