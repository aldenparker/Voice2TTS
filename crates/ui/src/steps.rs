//! Turning a first-run [`Step`] into a sentence.
//!
//! The only part of the first run that belongs to the window. What to fetch,
//! where it goes and which voice a fresh install gets are policy, and live in
//! [`voice2tts_engine::firstrun`]; the wording is presentation, and lives
//! here.

// The crate-level lints are relaxed for the generated Slint module alone --
// see this crate's Cargo.toml. Hand-written code holds the workspace line.
#![warn(clippy::pedantic, clippy::nursery)]

use voice2tts_engine::firstrun::Step;

/// A sentence for the window.
pub fn describe(step: &Step) -> String {
    match *step {
        Step::Fetching(ref what) => format!("Fetching {what}…"),
        Step::Ready { .. } => "Everything is here. Press Start.".to_owned(),
        Step::Stopped(ref why) => format!("Setting up stopped: {why}"),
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
}
