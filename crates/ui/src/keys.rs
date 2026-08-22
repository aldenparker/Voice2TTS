//! The three global keys, registered with the desktop.
//!
//! # Why this is in the interface and not in the engine
//!
//! Because a global hotkey is a window-system object. On Windows it is a
//! message sent to a thread with a message pump; on Wayland it is a portal
//! request that shows the user a dialogue. The graph has no window and no
//! business acquiring one, so it never asks whether a key is down — it reads a
//! flag somebody else set. See [`voice2tts_engine::stages::Shared::hold`].
//!
//! # A key that could not be bound is said out loud
//!
//! Another program may already own `ctrl+alt+v`. That is not a failure the app
//! can fix, and it is absolutely not one to swallow: push-to-talk with an
//! unregistered key is an app that looks like it is working and hears nothing.
//! Every failure here comes back as [`Advice`] and is shown in the window.
//!
//! 0.7's `hotkey.py` returned silently when a key failed to canonicalise.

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

use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::hotkey::{Hotkey, Key, Modifier};

/// What one of the three keys just did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pressed {
    /// The talk key went down.
    TalkDown,
    /// The talk key came up.
    TalkUp,
    /// The clipboard key was pressed.
    Clipboard,
    /// The stop key was pressed.
    Stop,
}

/// The three keys, and the desktop registration that keeps them alive.
///
/// Dropping this unregisters them, which is why the shell holds one for the
/// life of the process rather than binding them and forgetting.
pub struct Keys {
    /// Held, not read. Dropping it is what unregisters the keys.
    _manager: GlobalHotKeyManager,
    talk: u32,
    clipboard: u32,
    stop: u32,
}

impl std::fmt::Debug for Keys {
    /// The manager itself has no `Debug`, and there is nothing in it worth
    /// printing anyway: what a reader wants is which three ids are live.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Keys")
            .field("talk", &self.talk)
            .field("clipboard", &self.clipboard)
            .field("stop", &self.stop)
            .finish_non_exhaustive()
    }
}

impl Keys {
    /// Register the three keys, and say what could not be registered.
    ///
    /// Never fails as a whole: a machine where another program owns one of the
    /// combinations is a machine where the other two should still work, and
    /// where somebody needs telling which one to change.
    pub(crate) fn bind(
        talk: &Hotkey,
        clipboard: &Hotkey,
        stop: &Hotkey,
    ) -> (Option<Self>, Vec<Advice>) {
        let mut advice = Vec::new();

        let manager = match GlobalHotKeyManager::new() {
            Ok(manager) => manager,
            Err(why) => {
                advice.push(Advice::serious(
                    format!(
                        "No key combinations could be registered with the desktop ({why}). \
                         Push-to-talk will not work; the window's Say box still will."
                    ),
                    Where::Triggers,
                ));
                return (None, advice);
            }
        };

        let mut register = |what: &Hotkey, name: &str| -> u32 {
            let combination = translate(what);
            let id = combination.id();
            if let Err(why) = manager.register(combination) {
                advice.push(Advice::serious(
                    format!(
                        "{name} is set to {what}, and the desktop would not give it to us \
                         ({why}). Another program probably has it. Choose a different \
                         combination on the Speaking page."
                    ),
                    Where::Triggers,
                ));
            }
            id
        };

        let talk = register(talk, "The talk key");
        let clipboard = register(clipboard, "The clipboard key");
        let stop = register(stop, "The stop key");

        (
            Some(Self {
                _manager: manager,
                talk,
                clipboard,
                stop,
            }),
            advice,
        )
    }

    /// Whatever the keys have done since the last call.
    ///
    /// Never blocks. Called from the interface's own timer, so a key held down
    /// while the window is busy is a key whose release is still waiting when it
    /// looks again — which is the property that stops a stuck recording.
    pub(crate) fn since(&self) -> Vec<Pressed> {
        let mut happened = Vec::new();
        while let Ok(event) = GlobalHotKeyEvent::receiver().try_recv() {
            happened.extend(self.read(event));
        }
        happened
    }

    /// One event, as one of ours.
    ///
    /// `None` for a key we did not register — which can happen, because the
    /// channel is global to the process and another library in it may have
    /// registered its own.
    const fn read(&self, event: GlobalHotKeyEvent) -> Option<Pressed> {
        // The clipboard and stop keys act on press. Acting on release would
        // mean a key held down does nothing until let go, which reads as the
        // app having missed it.
        match event.state {
            HotKeyState::Pressed if event.id == self.talk => Some(Pressed::TalkDown),
            HotKeyState::Released if event.id == self.talk => Some(Pressed::TalkUp),
            HotKeyState::Pressed if event.id == self.clipboard => Some(Pressed::Clipboard),
            HotKeyState::Pressed if event.id == self.stop => Some(Pressed::Stop),
            HotKeyState::Pressed | HotKeyState::Released => None,
        }
    }
}

/// Our combination, in the shape the desktop wants.
fn translate(what: &Hotkey) -> HotKey {
    let mut modifiers = Modifiers::empty();
    for one in what.modifiers() {
        modifiers |= match one {
            Modifier::Ctrl => Modifiers::CONTROL,
            Modifier::Alt => Modifiers::ALT,
            Modifier::Shift => Modifiers::SHIFT,
            Modifier::Super => Modifiers::SUPER,
        };
    }
    HotKey::new(Some(modifiers), code(what.key()))
}

/// Our key, in the desktop's spelling.
///
/// Exhaustive, and it has to be: `wildcard_enum_match_arm` is forbidden in this
/// workspace, so adding a key to [`voice2tts_core::hotkey::Key`] breaks this
/// function rather than producing a key that silently maps to something else.
const fn code(key: Key) -> Code {
    match key {
        Key::A => Code::KeyA,
        Key::B => Code::KeyB,
        Key::C => Code::KeyC,
        Key::D => Code::KeyD,
        Key::E => Code::KeyE,
        Key::F => Code::KeyF,
        Key::G => Code::KeyG,
        Key::H => Code::KeyH,
        Key::I => Code::KeyI,
        Key::J => Code::KeyJ,
        Key::K => Code::KeyK,
        Key::L => Code::KeyL,
        Key::M => Code::KeyM,
        Key::N => Code::KeyN,
        Key::O => Code::KeyO,
        Key::P => Code::KeyP,
        Key::Q => Code::KeyQ,
        Key::R => Code::KeyR,
        Key::S => Code::KeyS,
        Key::T => Code::KeyT,
        Key::U => Code::KeyU,
        Key::V => Code::KeyV,
        Key::W => Code::KeyW,
        Key::X => Code::KeyX,
        Key::Y => Code::KeyY,
        Key::Z => Code::KeyZ,
        Key::Digit0 => Code::Digit0,
        Key::Digit1 => Code::Digit1,
        Key::Digit2 => Code::Digit2,
        Key::Digit3 => Code::Digit3,
        Key::Digit4 => Code::Digit4,
        Key::Digit5 => Code::Digit5,
        Key::Digit6 => Code::Digit6,
        Key::Digit7 => Code::Digit7,
        Key::Digit8 => Code::Digit8,
        Key::Digit9 => Code::Digit9,
        Key::F1 => Code::F1,
        Key::F2 => Code::F2,
        Key::F3 => Code::F3,
        Key::F4 => Code::F4,
        Key::F5 => Code::F5,
        Key::F6 => Code::F6,
        Key::F7 => Code::F7,
        Key::F8 => Code::F8,
        Key::F9 => Code::F9,
        Key::F10 => Code::F10,
        Key::F11 => Code::F11,
        Key::F12 => Code::F12,
        Key::Space => Code::Space,
        Key::Enter => Code::Enter,
        Key::Tab => Code::Tab,
        Key::Backspace => Code::Backspace,
        Key::Escape => Code::Escape,
        Key::Insert => Code::Insert,
        Key::Delete => Code::Delete,
        Key::Home => Code::Home,
        Key::End => Code::End,
        Key::PageUp => Code::PageUp,
        Key::PageDown => Code::PageDown,
        Key::Left => Code::ArrowLeft,
        Key::Right => Code::ArrowRight,
        Key::Up => Code::ArrowUp,
        Key::Down => Code::ArrowDown,
        Key::Comma => Code::Comma,
        Key::Period => Code::Period,
        Key::Slash => Code::Slash,
        Key::Semicolon => Code::Semicolon,
        Key::Quote => Code::Quote,
        Key::Backquote => Code::Backquote,
        Key::Minus => Code::Minus,
        Key::Equal => Code::Equal,
        Key::BracketLeft => Code::BracketLeft,
        Key::BracketRight => Code::BracketRight,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key this build offers has to reach the desktop as something.
    /// A key that mapped to the wrong code would be a combination that fires
    /// on a key nobody pressed — which is worse than one that never fires.
    #[test]
    fn every_key_has_its_own_code() {
        let mut seen = std::collections::BTreeSet::new();
        for key in Key::ALL {
            let mapped = code(*key);
            assert!(
                seen.insert(format!("{mapped:?}")),
                "{key:?} maps to a code another key already has"
            );
        }
        assert_eq!(seen.len(), Key::ALL.len());
    }

    /// The modifiers survive the trip. Losing one turns `ctrl+alt+v` into
    /// something that fires on a key somebody uses for typing.
    #[test]
    fn the_modifiers_survive_translation() {
        let ours = Hotkey::new([Modifier::Ctrl, Modifier::Alt], Key::V);
        let theirs = translate(&ours);
        assert!(theirs.mods.contains(Modifiers::CONTROL));
        assert!(theirs.mods.contains(Modifiers::ALT));
        assert!(!theirs.mods.contains(Modifiers::SHIFT));
    }

    /// A hotkey with no modifiers is legal, and must not gain any.
    #[test]
    fn a_bare_key_gains_no_modifiers() {
        let theirs = translate(&Hotkey::new([], Key::F8));
        assert!(theirs.mods.is_empty(), "{:?}", theirs.mods);
    }
}
