//! Starting with the desktop, and refusing to start twice.
//!
//! # Two copies is not a harmless mistake
//!
//! Both would register the same global keys — and only one of them can win, on
//! every platform, so the key would work and belong to the copy that is not the
//! one somebody is looking at. Both would open the microphone; on Windows,
//! whichever got there first. Both would speak into the same cable, over each
//! other.
//!
//! None of that fails loudly. It just behaves oddly, in a way nobody could
//! diagnose from the outside — so the second copy says what happened and
//! stops.
//!
//! # Why autostart is a setting and not a checkbox somewhere else
//!
//! Because it writes to the registry on Windows and a `.desktop` file on
//! Linux, and those are places a user has every right to know about. The
//! setting is read from the *system* rather than from the settings file: what
//! matters is what the desktop will actually do, and somebody who removed the
//! entry by hand should see it unticked.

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

use voice2tts_core::advice::{Advice, Where};

/// The name the running copy is known by.
///
/// Not the executable name: a portable copy and an installed one are still two
/// copies of the same app, and the point is to stop them running together.
const ONE_OF_US: &str = "voice2tts-8f3a1c";

/// The lock that says this is the only copy running.
///
/// Held for the life of the process; dropping it releases the name.
pub struct OnlyOne {
    _lock: single_instance::SingleInstance,
}

impl std::fmt::Debug for OnlyOne {
    /// The lock has no `Debug`, and there is nothing in it to print: holding
    /// one means exactly one thing, and that is the name.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnlyOne").field("as", &ONE_OF_US).finish()
    }
}

/// What claiming the lock found.
///
/// Three answers, because two were a lie: the lock *API failing* used to be
/// reported as "already running", which stopped the app entirely on exactly
/// the machines where the locking machinery is broken.
#[derive(Debug)]
pub enum Claimed {
    /// This is the only copy, and here is the lock to keep it that way.
    Ours(OnlyOne),
    /// Another copy holds the name.
    SomebodyElses,
    /// The lock machinery itself failed, and this is what it said.
    ///
    /// The caller carries on *without* the guarantee — one copy that might
    /// be joined by a second beats no copy at all — and says so in the log.
    Unknowable(String),
}

impl OnlyOne {
    /// Take the lock, or say what stood in the way.
    ///
    /// A second copy's job is to say so and stop — not to try to talk to the
    /// first, which would need a channel the app does not otherwise have and
    /// would fail on exactly the machines where it matters.
    pub(crate) fn claim() -> Claimed {
        match single_instance::SingleInstance::new(ONE_OF_US) {
            Ok(lock) if lock.is_single() => Claimed::Ours(Self { _lock: lock }),
            Ok(_taken) => Claimed::SomebodyElses,
            Err(why) => Claimed::Unknowable(why.to_string()),
        }
    }
}

/// What to say when a second copy is started.
#[must_use]
pub fn already_running() -> String {
    "Voice2TTS is already running — look for the microphone in the notification \
     area. Two copies would fight over the keyboard shortcuts and the \
     microphone, so this one has stopped."
        .to_owned()
}

/// Whether the desktop is set to start this app at login.
///
/// Asked of the system rather than remembered, so a user who removed the entry
/// by hand sees it unticked rather than seeing a setting that lies.
#[must_use]
pub fn starts_with_desktop() -> bool {
    launcher().is_some_and(|launcher| {
        launcher.is_enabled().unwrap_or_else(|why| {
            // The checkbox has to show something; false is the answer that
            // cannot start anything by surprise. But an unanswerable desktop
            // is worth a line in the log, not silence.
            tracing::warn!(%why, "the desktop would not say whether autostart is set");
            false
        })
    })
}

/// Ask the desktop to start this app at login, or to stop.
///
/// Returns advice when it could not be done: this writes to the registry or to
/// `~/.config/autostart`, and either can be locked down by policy on a machine
/// somebody does not own.
pub fn start_with_desktop(wanted: bool) -> Option<Advice> {
    let Some(launcher) = launcher() else {
        return Some(Advice::note(
            "Starting with the desktop is not supported on this system.",
            Where::Advanced,
        ));
    };
    let done = if wanted {
        launcher.enable()
    } else {
        launcher.disable()
    };
    done.err().map(|why| {
        Advice::note(
            format!("Starting with the desktop could not be changed: {why}"),
            Where::Advanced,
        )
    })
}

/// The autostart entry for whatever binary is running.
///
/// Built from the running executable's own path, so a portable copy registers
/// itself rather than whatever an installer once put in the registry.
fn launcher() -> Option<auto_launch::AutoLaunch> {
    let binary = match std::env::current_exe() {
        Ok(binary) => binary,
        Err(why) => {
            tracing::warn!(%why, "this executable will not say where it is");
            return None;
        }
    };
    auto_launch::AutoLaunchBuilder::new()
        .set_app_name("Voice2TTS")
        .set_app_path(&binary.to_string_lossy())
        // Started minimised to the tray. Somebody who asked for it at login
        // wants it listening, not a window in front of whatever they opened
        // their machine to do.
        .set_args(&["--hidden"])
        .build()
        .map_err(|why| {
            tracing::warn!(%why, "no autostart entry could be built");
            why
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The message has to say where to look. "Already running" on its own
    /// leaves somebody staring at a window that did not open.
    #[test]
    fn the_second_copy_says_where_the_first_one_is() {
        let said = already_running();
        assert!(said.contains("notification area"), "{said}");
        assert!(said.contains("keyboard shortcuts"), "{said}");
    }

    /// Asking the system is the whole point: a remembered answer would go
    /// stale the moment somebody edited the registry or the autostart folder.
    /// This only checks that asking does not panic -- on whatever machine it
    /// is run on, which is why it is run by hand: a unit test must not read
    /// this machine's registry.
    #[test]
    #[ignore = "reads the machine's autostart registry; run by hand"]
    fn asking_the_desktop_is_safe_to_do() {
        let _answer = starts_with_desktop();
    }
}
