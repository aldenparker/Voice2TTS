//! Turning a first-run [`Step`] into a sentence.
//!
//! The only part of the first run that belongs to the window. What to fetch,
//! where it goes and which voice a fresh install gets are policy, and live in
//! [`voice2tts_engine::firstrun`]; the wording is presentation, and lives
//! here.

// The crate-level lints are relaxed for the generated Slint module alone --
// see this crate's Cargo.toml. Hand-written code holds the workspace line.
#![warn(clippy::pedantic, clippy::nursery, clippy::wildcard_enum_match_arm)]
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

use voice2tts_engine::firstrun::Step;

/// A sentence for the first-run panel.
///
/// `Ready` means the *whole* first run finished, which is why it can say
/// "Press Start": a Models-page fetch of one thing goes through
/// [`describe_fetch`] instead, where the same step means one thing arrived.
pub fn describe(step: &Step) -> String {
    match *step {
        Step::Fetching(ref what) => format!("Fetching {what}…"),
        Step::Progress {
            ref what,
            done,
            total,
        } => progress_line(what, done, total),
        Step::Ready { .. } => "Everything is here. Press Start.".to_owned(),
        Step::Stopped(ref why) => format!("Setting up stopped: {why}"),
    }
}

/// "Fetching X… 120 of 484 MB (24%)", or a bare count when the server did
/// not say how big the file is.
fn progress_line(what: &str, done: u64, total: Option<u64>) -> String {
    let megabytes = |bytes: u64| bytes / 1_000_000;
    match total {
        Some(total) if total > 0 => format!(
            "Fetching {what}… {} of {} MB ({}%)",
            megabytes(done),
            megabytes(total),
            done.saturating_mul(100) / total
        ),
        Some(_) | None => format!("Fetching {what}… {} MB so far", megabytes(done)),
    }
}

/// A sentence for the Models page, where a fetch is one thing, not a setup.
pub fn describe_fetch(step: &Step) -> String {
    match *step {
        Step::Fetching(ref what) => format!("Fetching {what}…"),
        Step::Progress {
            ref what,
            done,
            total,
        } => progress_line(what, done, total),
        Step::Ready { .. } => "Installed, and it loads.".to_owned(),
        Step::Stopped(ref why) => format!("The fetch stopped: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each step has to say something different, or the window is a progress
    /// bar with no information in it.
    #[test]
    fn the_steps_say_different_things() {
        let fetching = describe(&Step::Fetching("a voice".to_owned()));
        let ready = describe(&Step::Ready {
            fetched_voice: None,
        });
        let stopped = describe(&Step::Stopped("no network".to_owned()));
        assert!(fetching.contains("a voice"), "{fetching}");
        assert!(ready.contains("Start"), "{ready}");
        assert!(stopped.contains("no network"), "{stopped}");
    }

    /// The number a person watches: megabytes of megabytes, with a percent
    /// when the size is known, and an honest count when it is not.
    #[test]
    fn progress_reads_as_megabytes_and_a_percent() {
        let known = describe(&Step::Progress {
            what: "the small recognition model".to_owned(),
            done: 120_000_000,
            total: Some(484_000_000),
        });
        assert!(known.contains("120 of 484 MB"), "{known}");
        assert!(known.contains("24%"), "{known}");
        let unknown = describe_fetch(&Step::Progress {
            what: "a voice".to_owned(),
            done: 5_000_000,
            total: None,
        });
        assert!(unknown.contains("5 MB so far"), "{unknown}");
    }

    /// One fetch finishing is not "press Start": the Models page says what
    /// happened to the one thing, and nothing about the rest of the app.
    #[test]
    fn a_single_fetch_does_not_claim_the_whole_setup() {
        let ready = describe_fetch(&Step::Ready {
            fetched_voice: None,
        });
        assert!(!ready.contains("Start"), "{ready}");
        assert!(ready.contains("Installed"), "{ready}");
        let stopped = describe_fetch(&Step::Stopped("no network".to_owned()));
        assert!(stopped.contains("no network"), "{stopped}");
    }
}
