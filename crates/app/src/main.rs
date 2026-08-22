//! The binary: wiring, logging, command line.
//!
//! Deliberately thin. Anything with a decision in it belongs in a library crate
//! where it can be tested without starting the application — which is why this
//! file parses arguments, starts logging, and then calls something else.
//!
//! # Why the command line is built rather than derived
//!
//! `#[derive(Parser)]` expands to code carrying `#[allow(clippy::restriction)]`,
//! and this workspace **forbids** `clippy::wildcard_enum_match_arm` — the one
//! lint the whole rewrite exists for. `forbid` has no exception mechanism, by
//! design, so the derive is a hard compile error here.
//!
//! Weakening the lint to accommodate a convenience macro would be the tail
//! wagging the dog. `clap`'s builder API costs about forty more lines, produces
//! exactly the same interface, and — the part that is actually worth
//! something — means no third-party macro gets to switch our lints off inside
//! our own crate.
//!
//! # Exit codes
//!
//! `0` for success and `1` for anything else. Not a rich scheme: the message is
//! where the information is, and a shell script that needs to tell one failure
//! from another is a script that should be reading the message.

// A binary crate has no external surface at all, so `unreachable_pub` says
// every `pub` is a lie and `redundant_pub_crate` says every `pub(crate)` is
// noise. They cannot both be satisfied here. `pub(crate)` is the one that
// still means something to a reader -- "visible across this binary, and only
// this binary" -- so it stays, and the lint that objects is expected away
// once, with the reason, rather than argued with in twenty places.
#![expect(
    clippy::redundant_pub_crate,
    reason = "a binary crate exports nothing, so this lint and `unreachable_pub` \
              contradict each other for every item shared between its modules"
)]
// A release build on Windows is a windowed program: no console of its own, so
// double-clicking it -- or the autostart entry -- opens the window and nothing
// else. Without this every launch from Explorer came with a black console
// window behind it. The subcommands still print when run from a terminal,
// because `console::attach_parent` borrows the terminal's console; see there.
// Debug builds keep the console, which is where panics and `--verbose` go.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        reason = "see voice2tts-core: a panic and its message ARE how a test \
                  reports failure, so the lints that forbid one are lifted \
                  inside test code and nowhere else."
    )
)]

pub(crate) mod commands;
pub(crate) mod console;
pub(crate) mod logging;
pub(crate) mod report;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Arg, ArgAction, ArgMatches, value_parser};
use voice2tts_core::pcm::SampleRate;

use voice2tts_engine::places::Places;

/// What the user asked the binary to do, once the arguments have been read.
///
/// A type rather than a `&str` and a bag of matches. `main` reads `clap`'s
/// output exactly once, here, and everything after this point is checked.
#[derive(Debug)]
enum Command {
    /// Recognise speech in a WAV file.
    Transcribe {
        /// The file to read.
        file: PathBuf,
        /// A model directory overriding the settings.
        model: Option<PathBuf>,
    },
    /// Synthesise text to a WAV file.
    Say {
        /// What to say.
        text: String,
        /// Where to write it.
        out: PathBuf,
        /// A voice key overriding the settings.
        voice: Option<String>,
        /// A sample rate to write at, instead of the voice's own.
        rate: Option<SampleRate>,
    },
    /// List the installed voices, or fetch one.
    Voices {
        /// A voice to fetch, instead of listing.
        wanted: Option<String>,
    },
    /// Run the whole thing with no window.
    Run {
        /// Say this once at startup, without waiting for speech.
        say_first: Option<String>,
        /// Stop after this many seconds, instead of running until Ctrl+C.
        seconds: Option<u64>,
    },
    /// List or fetch recognition models.
    Models {
        /// A key to fetch, instead of listing.
        wanted: Option<String>,
    },
    /// List or install translation pairs.
    Pairs {
        /// A source and target to install, instead of listing.
        wanted: Option<(String, String)>,
    },
    /// List the microphones and output devices that are here.
    Devices,
    /// Fetch the pieces the binary cannot carry itself.
    Setup,
    /// Show what the app would do with the current settings.
    Plan,
    /// Say whether the graphics card can be used, and fetch what it needs.
    Cuda {
        /// Download NVIDIA's runtime libraries as well as reporting.
        fetch: bool,
    },
    /// See whether there is a newer release.
    Update {
        /// Download it as well as reporting it.
        fetch: bool,
    },
    /// Open the window. What a double click does.
    Window {
        /// Go straight to the notification area, listening.
        hidden: voice2tts_ui::Hidden,
    },
}

/// Why the command line could not be turned into a [`Command`].
///
/// Everything `clap` can check, `clap` checks. This is for the one thing it
/// cannot: a number that is syntactically fine and semantically impossible.
#[derive(Debug, thiserror::Error)]
enum ArgumentFault {
    /// A sample rate outside anything a device or model works at.
    #[error("--rate {asked} is not a sample rate anything works at (8000 to 192000)")]
    Rate {
        /// What was typed.
        asked: u32,
    },
    /// `clap` guarantees required arguments are present, so this is a mistake
    /// in the definition above rather than in what the user typed.
    #[error("internal: the command line definition is missing {what}")]
    Missing {
        /// Which argument.
        what: &'static str,
    },
}

/// The command line, described once.
fn interface() -> clap::Command {
    let where_to_live = Arg::new("data")
        .long("data")
        .global(true)
        .value_name("DIR")
        .value_parser(value_parser!(PathBuf))
        .help("Keep settings, models and voices here instead of the usual place")
        .long_help(
            "Everything the app reads and writes lives under this directory. \
             Also settable as VOICE2TTS_DATA. A portable install points both at \
             a directory beside the binary.",
        );

    let verbose = Arg::new("verbose")
        .long("verbose")
        .short('v')
        .global(true)
        .action(ArgAction::SetTrue)
        .help("Say more about what is happening (RUST_LOG overrides this)");

    clap::Command::new("voice2tts")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Speak, get recognised, get re-spoken through a virtual microphone.")
        // No subcommand opens the window. Somebody who double-clicked the
        // binary is not asking for help with a command line they never typed;
        // they are asking for the app.
        .arg_required_else_help(false)
        .subcommand_required(false)
        .arg(where_to_live)
        .arg(hidden())
        .arg(verbose)
        .subcommand(transcribing())
        .subcommand(saying())
        .subcommand(running())
        .subcommand(
            clap::Command::new("pairs")
                .about("List the translation pairs that are here, or install one")
                .arg(Arg::new("source").value_name("SOURCE").requires("target"))
                .arg(Arg::new("target").value_name("TARGET")),
        )
        .subcommand(
            clap::Command::new("models")
                .about("List the recognition models that are here, or fetch one")
                .arg(
                    Arg::new("key")
                        .value_name("KEY")
                        .help("A model to fetch, such as `small`"),
                ),
        )
        .subcommand(
            clap::Command::new("devices")
                .about("List the microphones and output devices that are here"),
        )
        .subcommand(
            clap::Command::new("setup")
                .about("Fetch the pieces this build needs and cannot carry itself"),
        )
        .subcommand(
            clap::Command::new("voices")
                .about("List the installed voices, or fetch one")
                .arg(
                    Arg::new("key")
                        .value_name("KEY")
                        .help("A voice to fetch, such as `de_DE-thorsten-medium`"),
                ),
        )
        .subcommand(
            clap::Command::new("plan")
                .about("Show what the app would do with the current settings"),
        )
        .subcommand(
            clap::Command::new("cuda")
                .about("Say whether the graphics card can be used, and fetch what it needs")
                .arg(
                    Arg::new("get")
                        .long("get")
                        .action(ArgAction::SetTrue)
                        .help("Fetch NVIDIA's runtime libraries (about 1.3 GB)"),
                ),
        )
        .subcommand(
            clap::Command::new("update")
                .about("See whether there is a newer release, and optionally fetch it")
                .arg(
                    Arg::new("get")
                        .long("get")
                        .action(ArgAction::SetTrue)
                        .help("Download it too. It is verified and never run."),
                ),
        )
        .subcommand(
            clap::Command::new("window")
                .about("Open the settings window (the default when nothing is asked for)")
                .arg(hidden()),
        )
}

/// `--hidden`, on the bare command and on `window` -- the two spellings of
/// "open the app" -- and nowhere else. It was `global` once, which let
/// `voice2tts run --hidden` parse and then ignore it.
fn hidden() -> Arg {
    Arg::new("hidden")
        .long("hidden")
        .action(ArgAction::SetTrue)
        .help("Start listening in the notification area, with no window")
        .long_help(
            "What the autostart entry passes. The tray icon is there either \
             way, so there is always a way back to the window.",
        )
}

/// `voice2tts transcribe`.
fn transcribing() -> clap::Command {
    clap::Command::new("transcribe")
        .about("Recognise speech in a WAV file and print the transcript")
        .arg(
            Arg::new("file")
                .required(true)
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("Any rate, any bit depth, mono or stereo"),
        )
        .arg(
            Arg::new("model")
                .long("model")
                .value_name("DIR")
                .value_parser(value_parser!(PathBuf))
                .help("A recognition model directory, instead of the one in the settings"),
        )
}

/// `voice2tts say`.
fn saying() -> clap::Command {
    clap::Command::new("say")
        .about("Synthesise text through a voice and write it to a WAV file")
        .arg(
            Arg::new("text")
                .required(true)
                .value_name("TEXT")
                .help("What to say"),
        )
        .arg(
            Arg::new("out")
                .long("out")
                .short('o')
                .required(true)
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("Where to write it"),
        )
        .arg(
            Arg::new("voice")
                .long("voice")
                .value_name("KEY")
                .help("A voice key, instead of the one in the settings"),
        )
        .arg(
            Arg::new("rate")
                .long("rate")
                .value_name("HZ")
                .value_parser(value_parser!(u32))
                .help("Write at this sample rate instead of the voice's own"),
        )
}

/// `voice2tts run`.
fn running() -> clap::Command {
    clap::Command::new("run")
        .about("Speak into the microphone and hear it come out, with no window")
        .arg(
            Arg::new("for")
                .long("for")
                .value_name("SECONDS")
                .value_parser(value_parser!(u64))
                .help("Stop after this long, instead of running until Ctrl+C"),
        )
        .arg(
            Arg::new("say")
                .long("say")
                .value_name("TEXT")
                .help("Say this once at startup, without waiting for speech"),
        )
}

/// Turn `clap`'s output into a [`Command`].
fn understand(matches: &ArgMatches) -> Result<Command, ArgumentFault> {
    match matches.subcommand() {
        Some(("transcribe", args)) => Ok(Command::Transcribe {
            file: args
                .get_one::<PathBuf>("file")
                .cloned()
                .ok_or(ArgumentFault::Missing { what: "FILE" })?,
            model: args.get_one::<PathBuf>("model").cloned(),
        }),
        Some(("say", args)) => {
            // The one check `clap` cannot make. Refused here rather than in the
            // resampler, so the message names the flag that was typed.
            let rate = match args.get_one::<u32>("rate") {
                Some(hz) => Some(
                    SampleRate::try_new(*hz)
                        .map_err(|_ignored| ArgumentFault::Rate { asked: *hz })?,
                ),
                None => None,
            };
            Ok(Command::Say {
                text: args
                    .get_one::<String>("text")
                    .cloned()
                    .ok_or(ArgumentFault::Missing { what: "TEXT" })?,
                out: args
                    .get_one::<PathBuf>("out")
                    .cloned()
                    .ok_or(ArgumentFault::Missing { what: "--out" })?,
                voice: args.get_one::<String>("voice").cloned(),
                rate,
            })
        }
        Some(("run", args)) => Ok(Command::Run {
            seconds: args.get_one::<u64>("for").copied(),
            say_first: args.get_one::<String>("say").cloned(),
        }),
        Some(("models", args)) => Ok(Command::Models {
            wanted: args.get_one::<String>("key").cloned(),
        }),
        Some(("pairs", args)) => Ok(Command::Pairs {
            // `clap` enforces that a source without a target is refused, so
            // the pair is either both or neither.
            wanted: args
                .get_one::<String>("source")
                .cloned()
                .zip(args.get_one::<String>("target").cloned()),
        }),
        Some(("devices", _args)) => Ok(Command::Devices),
        Some(("setup", _args)) => Ok(Command::Setup),
        Some(("voices", args)) => Ok(Command::Voices {
            wanted: args.get_one::<String>("key").cloned(),
        }),
        Some(("plan", _args)) => Ok(Command::Plan),
        Some(("cuda", args)) => Ok(Command::Cuda {
            fetch: args.get_flag("get"),
        }),
        Some(("update", args)) => Ok(Command::Update {
            fetch: args.get_flag("get"),
        }),
        Some(("window", args)) => Ok(Command::Window {
            hidden: hiding(args.get_flag("hidden")),
        }),
        // `subcommand_required` means `clap` has already refused everything
        // else, so this arm is what a new subcommand added above and not wired
        // in here would reach.
        Some((other, _args)) => Err(ArgumentFault::Missing {
            what: Box::leak(format!("a handler for `{other}`").into_boxed_str()),
        }),
        // Nothing asked for is the window. See `interface`.
        None => Ok(Command::Window {
            hidden: hiding(matches.get_flag("hidden")),
        }),
    }
}

/// The flag, as the thing it means.
///
/// One place, so `true` never travels far enough to be read the wrong way
/// round. See [`voice2tts_ui::Hidden`].
const fn hiding(asked: bool) -> voice2tts_ui::Hidden {
    if asked {
        voice2tts_ui::Hidden::Yes
    } else {
        voice2tts_ui::Hidden::No
    }
}

fn main() -> ExitCode {
    console::attach_parent();
    let matches = interface().get_matches();

    let root = matches.get_one::<PathBuf>("data").cloned();
    let places = match root.map_or_else(Places::find, Places::at) {
        Ok(places) => places,
        Err(why) => {
            // Before logging exists, because logging needs somewhere to write.
            report::problem(&why.to_string());
            return ExitCode::FAILURE;
        }
    };

    // Held for the whole run: dropping it stops the background writer, and the
    // last lines before a failure are the ones anybody wants.
    let _logging = logging::start(&places.logs(), matches.get_flag("verbose"));
    tracing::debug!(root = %places.root().display(), "data directory");

    let asked = match understand(&matches) {
        Ok(command) => command,
        Err(why) => {
            report::problem(&why.to_string());
            return ExitCode::FAILURE;
        }
    };

    match run(asked, &places) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            tracing::error!(fault = %why, "the command failed");
            report::problem(&why.to_string());
            ExitCode::FAILURE
        }
    }
}

/// Dispatch, so that `main` has one shape and one exit.
fn run(asked: Command, places: &Places) -> Result<(), commands::Fault> {
    match asked {
        Command::Transcribe { file, model } => commands::transcribe(places, &file, model),
        Command::Say {
            text,
            out,
            voice,
            rate,
        } => commands::say(places, &text, &out, voice, rate),
        Command::Run { seconds, say_first } => commands::run(places, seconds, say_first),
        Command::Models { wanted } => commands::models(places, wanted),
        Command::Pairs { wanted } => commands::pairs(places, wanted),
        Command::Devices => commands::devices(places),
        Command::Setup => commands::setup(places),
        Command::Voices { wanted } => commands::voices(places, wanted),
        Command::Plan => commands::show_plan(places),
        Command::Cuda { fetch } => commands::cuda(fetch),
        Command::Update { fetch } => commands::update(places, fetch),
        Command::Window { hidden } => commands::window(places, hidden),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `clap` checks its own definition, and a mistake in it is a mistake
    /// nobody sees until a user types the command. This is that check, run
    /// every build.
    #[test]
    fn the_command_line_definition_is_coherent() {
        interface().debug_assert();
    }

    #[test]
    fn transcribe_takes_a_file() {
        let matches = interface()
            .try_get_matches_from(["voice2tts", "transcribe", "hello.wav"])
            .expect("a valid command line");
        let asked = understand(&matches).expect("a complete command");
        assert!(
            matches!(asked, Command::Transcribe { ref file, model: None } if file == Path::new("hello.wav")),
            "{asked:?}"
        );
    }

    /// A rate that is syntactically a number and semantically nothing is
    /// refused with a message naming the flag, not a resampler error naming
    /// two numbers the user never typed.
    #[test]
    fn an_impossible_rate_names_the_flag() {
        let matches = interface()
            .try_get_matches_from([
                "voice2tts",
                "say",
                "hello",
                "-o",
                "out.wav",
                "--rate",
                "3",
            ])
            .expect("a valid command line");
        let refused = understand(&matches).expect_err("3 Hz is not a sample rate");
        assert!(refused.to_string().contains("--rate"), "{refused}");
    }

    #[test]
    fn say_needs_somewhere_to_write() {
        let refused = interface().try_get_matches_from(["voice2tts", "say", "hello"]);
        assert!(refused.is_err(), "--out is required");
    }

    /// Running with no subcommand opens the window.
    ///
    /// This test used to assert the opposite, and the opposite was right while
    /// there was no window: an app with only subcommands should say what they
    /// are rather than sit there. Now there is one, and somebody who
    /// double-clicked the binary is not asking for help with a command line
    /// they never typed.
    #[test]
    fn no_subcommand_opens_the_window() {
        let matches = interface()
            .try_get_matches_from(["voice2tts"])
            .expect("no subcommand is allowed");
        assert!(matches!(understand(&matches), Ok(Command::Window { .. })));
    }

    /// And it can still be asked for by name, so a shortcut or a desktop entry
    /// can be explicit about what it is starting.
    #[test]
    fn the_window_can_also_be_asked_for() {
        let matches = interface()
            .try_get_matches_from(["voice2tts", "window"])
            .expect("window is a subcommand");
        assert!(matches!(understand(&matches), Ok(Command::Window { .. })));
    }

    /// `--hidden` is what the autostart entry passes, and reading it the wrong
    /// way round would mean the app opened a window every time somebody logged
    /// in.
    #[test]
    fn hidden_means_hidden() {
        let matches = interface()
            .try_get_matches_from(["voice2tts", "--hidden"])
            .expect("a global flag");
        assert!(matches!(
            understand(&matches),
            Ok(Command::Window {
                hidden: voice2tts_ui::Hidden::Yes
            })
        ));

        let shown = interface()
            .try_get_matches_from(["voice2tts"])
            .expect("no flag");
        assert!(matches!(
            understand(&shown),
            Ok(Command::Window {
                hidden: voice2tts_ui::Hidden::No
            })
        ));
    }

    use std::path::Path;
}
