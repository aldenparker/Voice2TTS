//! Settings in, a plan and a running graph out — in one place, for both faces.
//!
//! # The 0.7 disease, named
//!
//! 0.7 had five modules reasoning independently about the same three questions:
//! what will be heard, what will be spoken, and whether this build can
//! pronounce it. `config.validate()`, `gui._render_route()`, `plan.py`,
//! `diagnostics.py` and `tts.py` each worked it out for themselves, and they
//! did not agree. A bug report sent from translate mode carried a "voice
//! language mismatch" warning that was true of a mode the user was not in.
//!
//! There is one answer here and both front ends read it. The terminal renders
//! [`plan_for`]; so does the settings window; so does the bug report. They
//! cannot disagree, because there is nothing for them to disagree *with*.
//!
//! # Proved before a thread starts
//!
//! [`session_for`] loads the voice, the chain and the runtime before it builds
//! anything. A graph that comes up and then reports that it has no voice is a
//! graph somebody has to stop again — and, worse, one that has already told the
//! person it is listening.

use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::endpoint::Endpointing;
use voice2tts_core::language::Language;
use voice2tts_core::modes::RecognitionMode;
use voice2tts_core::modes::SttDevice;
use voice2tts_core::plan::{self, Plan, RunsOn, Voice, WhyProcessor};
use voice2tts_core::settings::{Settings, Translation};
use voice2tts_core::substitutions::Substituter;
use voice2tts_models::cuda::Usable;
use voice2tts_models::runtime::{self, Onnx};
use voice2tts_models::voices::Catalogue;

use crate::places::Places;
use crate::session::Session;
use crate::stages::{Composing, Listening, Recognising, Speaking};

/// Why a session could not be built.
///
/// Not "why it stopped" — a stage that fails while running is
/// [`crate::events::Event::Recovering`] or
/// [`crate::events::Event::Stopped`], and the difference matters: this is the
/// list of things that can be said *before* anybody is told the app is
/// listening.
#[derive(Debug, thiserror::Error)]
pub enum StartFault {
    /// ONNX Runtime could not be loaded, so nothing can speak or listen.
    #[error(transparent)]
    Onnx(#[from] voice2tts_models::runtime::OnnxFault),
    /// A translation model would not load.
    #[error(transparent)]
    Translate(#[from] voice2tts_models::translate::TranslateFault),
    /// The settings name a voice that is not installed, or none at all.
    #[error("{what}")]
    NoVoice {
        /// Which of the two it is, in a sentence.
        what: String,
    },
}

/// What the app would do with these settings, and what the voice scan said.
///
/// The voice library the plan is given holds the chosen voice — proved by
/// loading it — and any candidate replacement in the language that will
/// actually be spoken. Every other installed voice is left out on purpose:
/// suggesting one that has not been loaded is exactly the "present means
/// working" claim this app stopped making.
///
/// The candidate's language comes from a *provisional plan* built with only
/// the chosen voice, so the question "what will actually be spoken" has one
/// owner — [`Plan`]'s own `settle_output`. The hand-rolled copy this used to
/// keep disagreed with it: with a missing route the plan speaks the heard
/// language, but the copy said the target, so "the voice library can fetch
/// one" fired even when a suitable voice was already installed. The rebuild
/// is two pure `core` calls; each voice is still proved exactly once.
///
/// The advice is [`Catalogue::scan`]'s: files in the voices directory that
/// are not usable voices. Dropping it on the floor was how the window showed
/// a clean bill over a directory of broken downloads.
///
/// `override_voice` is for `voice2tts say --voice`, which asks what would
/// happen with a voice that is not the chosen one.
#[must_use]
pub fn plan_for(
    places: &Places,
    settings: &Settings,
    runtime: Onnx,
    override_voice: Option<&str>,
) -> (Plan, Vec<Advice>) {
    let (catalogue, scan_advice) = Catalogue::scan(&places.voices());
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

    // What will actually be spoken, decided by the plan itself. The library
    // never influences that answer, so the provisional plan's is final.
    let runs_on = runs_on_for(settings);
    let provisional = plan::with_voice(
        settings,
        &recogniser,
        &library,
        route.clone(),
        runs_on,
        override_voice,
    );
    let wanted = provisional.spoken().language();

    // A replacement is only worth naming if it works, so it is proved too --
    // one voice, not the whole library, because that is all the plan needs.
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

    let plan = plan::with_voice(
        settings,
        &recogniser,
        &library,
        route,
        runs_on,
        override_voice,
    );
    (plan, scan_advice)
}

/// Build the whole graph, ready to start.
///
/// Everything that can be proved is proved here, before a thread exists. The
/// advice is everything worth saying that is not a failure — a substitution
/// rule that would not compile, a GPU that was asked for and is not there.
///
/// # Errors
///
/// [`StartFault`] when something the graph cannot run without is missing.
pub fn session_for(
    places: &Places,
    settings: &Settings,
    plan: &Plan,
    runtime: Onnx,
) -> Result<(Session, Vec<Advice>), StartFault> {
    let mut advice = Vec::new();

    let (catalogue, scan_advice) = Catalogue::scan(&places.voices());
    advice.extend(scan_advice);

    let Some(key) = settings.voice() else {
        return Err(StartFault::NoVoice {
            what: "No voice is chosen".to_owned(),
        });
    };
    let Some(voice) = catalogue.find(key) else {
        return Err(StartFault::NoVoice {
            what: format!("The voice {key:?} is not installed"),
        });
    };

    let (device, gpu_advice) = device_for(settings);
    advice.extend(gpu_advice);
    // Before the voice is loaded, and before any stage thread exists. See
    // `find_the_dictionaries`.
    advice.extend(find_the_dictionaries(places));
    // "This machine will not say how parallel it is" is worth a line in the
    // window -- resolve() itself runs deep inside model loading with nowhere
    // to report to. See `voice2tts_models::threads`.
    advice.extend(voice2tts_models::threads::unknown_parallelism(
        settings.threads(),
    ));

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
    advice.extend(source_advice);
    advice.extend(target_advice);

    let session = Session::builder()
        .listening(Listening::new(
            voice2tts_audio::devices::Chosen::from_setting(settings.microphone()),
            Endpointing::default(),
            places.detector(),
            runtime,
            settings.trigger(),
        ))
        .recognising(
            Recognising::builder()
                .model(places.model(settings.model()))
                .device(device)
                .runs_on(runs_on_for(settings))
                .compute(settings.compute())
                .language(settings.heard())
                .task(settings.translation().task())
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
            voice2tts_audio::devices::Chosen::from_setting(settings.speaker()),
            settings.monitor_gain(),
            runtime,
        ))
        // The recognition mode changes the SHAPE of the graph rather than a
        // flag inside it. `Settings::parse` has already refused streaming under
        // push-to-talk, so this is a choice that has been checked.
        // Nothing is reviewed unless a timeout was asked for, and a timeout
        // cannot be zero -- so "review is on with no deadline" has nowhere to
        // live. See `crate::stages::review`.
        .maybe_reviewing(settings.review())
        .maybe_overlapping(match settings.recognition() {
            RecognitionMode::Sentence => None,
            RecognitionMode::Streaming => {
                Some(voice2tts_core::streaming::Streaming::default())
            }
        })
        .build();

    Ok((session, advice))
}

/// Point espeak-ng at its pronunciation data, once, before any thread exists.
///
/// Called wherever [`voice2tts_models::runtime::Onnx::load`] is, and for the
/// same reason: both are "prove the thing this app cannot run without, at
/// startup, where it can be reported". A missing runtime and missing
/// dictionaries are the same class of failure and deserve the same treatment.
///
/// Returns advice rather than failing, because the app is still worth opening:
/// somebody with no pronunciation data can still change their settings, read
/// the plan and see what is wrong — which is exactly what they need to do.
#[must_use]
pub fn find_the_dictionaries(places: &Places) -> Option<Advice> {
    voice2tts_models::espeak::point_at_the_data(Some(places.root()))
        .err()
        // `Install`, not `Voice`: no setting on any tab puts twelve megabytes
        // of dictionaries beside the binary. A Fix button that turned to the
        // Voice tab was a button that did nothing.
        .map(|why| Advice::serious(why.to_string(), Where::Install))
}

/// The startup ceremony: point espeak at its data, load ONNX Runtime.
///
/// One function because the two always travel together — anything that will
/// load a model might go on to speak — and because the espeak call writes a
/// process-wide environment variable, which is only sound before any stage
/// thread exists. One reachable call path is how that stays true; the same
/// ritual used to be spelled at three sites.
///
/// The runtime comes back as a `Result`, not flattened: the CLI propagates
/// [`voice2tts_models::runtime::OnnxFault`] as a hard fault, while the window
/// treats a missing runtime as a first run. Flattening here would force one
/// of them to lie. The advice is espeak's, when its data cannot be found.
pub fn boot(
    places: &Places,
) -> (
    Result<Onnx, voice2tts_models::runtime::OnnxFault>,
    Vec<Advice>,
) {
    let advice = find_the_dictionaries(places).into_iter().collect();
    (Onnx::load(Some(places.root())), advice)
}

/// Where the models will run, and what to say if it is not where you asked.
///
/// Public because `voice2tts transcribe` needs the same answer for one file
/// that the graph needs for a session, and two ways of asking "is the GPU
/// usable" is one more than there should be.
#[must_use]
pub fn device_for(settings: &Settings) -> (runtime::Device, Option<Advice>) {
    runtime::choose_device(settings.device(), cuda_is_usable())
}

/// Where the models run, as the plan says it: the device with its *why*.
///
/// The same answer as [`device_for`] with the second half of the sentence
/// attached, because "processor" on a machine with a graphics card is a
/// sentence that needs one — and the three reasons each call for a different
/// thing: a setting, a different build, or the libraries.
#[must_use]
pub fn runs_on_for(settings: &Settings) -> RunsOn {
    let (device, _advice) = device_for(settings);
    match device {
        runtime::Device::Cuda => RunsOn::GraphicsCard,
        runtime::Device::Cpu => RunsOn::Processor(
            match (settings.device(), voice2tts_models::cuda::usable()) {
                (SttDevice::Cpu, _) | (SttDevice::Auto | SttDevice::Cuda, Usable::Yes) => {
                    WhyProcessor::Chosen
                }
                (SttDevice::Auto | SttDevice::Cuda, Usable::NotBuiltIn) => {
                    WhyProcessor::NotBuiltIn
                }
                (SttDevice::Auto | SttDevice::Cuda, Usable::Missing { .. }) => {
                    WhyProcessor::LibrariesMissing
                }
            },
        ),
    }
}

/// Whether CUDA's runtime libraries can actually be loaded.
///
/// Not "does this machine have an NVIDIA card", and no longer "was this build
/// compiled with CUDA" either — that was a placeholder, and it was the exact
/// shape of claim this project exists to stop making. It asks the loader,
/// which is what `CTranslate2` will do moments later, in the same way. See
/// [`voice2tts_models::cuda`].
fn cuda_is_usable() -> bool {
    voice2tts_models::cuda::usable().is_yes()
}
