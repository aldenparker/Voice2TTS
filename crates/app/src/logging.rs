//! Where the log goes, and why there are two of them.
//!
//! **The file is for the bug report.** It rotates daily, it keeps everything at
//! `debug`, and its whole purpose is that somebody can attach it after the
//! thing went wrong. 0.7's log was the only record of every repair the app made
//! to a settings file, which is why a corrected configuration was
//! indistinguishable from a correct one.
//!
//! **The console is for whoever is looking.** A CLI run gets `info` and above
//! on stderr, so `voice2tts transcribe` says what it loaded without being asked
//! twice. A windowed build has no console at all, which is why `println!` is
//! banned workspace-wide and every message in this app goes through `tracing`.
//!
//! # `RUST_LOG` still works
//!
//! `RUST_LOG=voice2tts_models=trace` overrides the console filter. That is the
//! one thing to ask a user to do before asking them for a build with different
//! logging in it.

use std::path::Path;

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{EnvFilter, Layer as _, fmt};

/// Keeps the background log writer alive.
///
/// `tracing-appender` writes on its own thread and flushes when this is
/// dropped. Dropping it early is how the last few lines before a crash — the
/// only ones anybody wants — go missing, so it is `#[must_use]` and `main`
/// holds it for the whole run.
#[must_use = "dropping this stops the log being written, and the last lines are the ones that matter"]
#[derive(Debug)]
#[non_exhaustive]
pub(crate) struct Logging {
    _writer: Option<WorkerGuard>,
}

/// Start logging to the console and, if it can, to a rotating file.
///
/// Never fails. A log directory that cannot be written is worth saying once on
/// the console and carrying on without: refusing to start because the app
/// cannot write its own diagnostics would be the diagnostics preventing the
/// thing they exist to diagnose.
pub(crate) fn start(logs: &Path, verbose: bool) -> Logging {
    // ONNX Runtime narrates its own graph optimisation at `info` — thirty
    // lines per model, naming constants it removed. Useful exactly once, when
    // a model will not load, and noise every other time. `RUST_LOG=ort=info`
    // brings it back for that once.
    let console_default = if verbose {
        "debug,ort=warn"
    } else {
        "info,ort=warn"
    };
    let console = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_ignored| EnvFilter::new(console_default));

    let to_console = fmt::layer()
        .with_writer(std::io::stderr)
        .with_target(false)
        .without_time()
        .with_filter(console);

    let (to_file, guard, file_trouble) = match tracing_appender::rolling::Builder::new()
        .rotation(tracing_appender::rolling::Rotation::DAILY)
        .filename_prefix("voice2tts")
        .filename_suffix("log")
        // Seven days is a week of use, which is long enough for somebody to
        // notice a problem and get round to reporting it, and short enough
        // that the directory never becomes a thing anybody has to manage.
        .max_log_files(7)
        .build(logs)
    {
        Ok(file) => {
            let (writer, guard) = tracing_appender::non_blocking(file);
            let layer = fmt::layer()
                .with_writer(writer)
                .with_ansi(false)
                .with_filter(EnvFilter::new("debug,ort=info"));
            (Some(layer), Some(guard), None)
        }
        Err(why) => (None, None, Some(why.to_string())),
    };

    let started = tracing_subscriber::registry()
        .with(to_console)
        .with(to_file)
        .try_init();

    if started.is_ok() {
        tracing::debug!(
            version = env!("CARGO_PKG_VERSION"),
            logs = %logs.display(),
            "logging started"
        );
        // Said once, on the console, and then carried on without the file:
        // a bug report with no log is worse than one with a line saying why.
        if let Some(why) = file_trouble {
            tracing::warn!(
                %why,
                logs = %logs.display(),
                "the log directory could not be opened; logging to the console only"
            );
        }
    }

    Logging { _writer: guard }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Starting twice must not panic. A test binary runs many things in one
    /// process, and so does a GUI build that starts logging before it knows
    /// where its data directory is.
    #[test]
    fn starting_twice_is_not_a_crash() {
        let logs = std::env::temp_dir().join("voice2tts-tests").join("logs");
        let first = start(&logs, false);
        let second = start(&logs, true);
        drop(second);
        drop(first);
    }

    /// A log directory that cannot be written is not a reason to refuse to
    /// start. The diagnostics must not prevent the thing they diagnose.
    #[test]
    fn an_unwritable_log_directory_does_not_stop_the_app() {
        let impossible = Path::new("").join("\0no-such-place");
        let started = start(&impossible, false);
        drop(started);
    }
}
