//! A key combination, as a value rather than as a string.
//!
//! # Rung 2 of the ladder, and the example the tenet is written around
//!
//! `crates/README.md` uses this exact case: *a hotkey is `{ modifiers, key }`,
//! not `"ctrl+alt+v"`*. Written as a string there is nothing to stop
//! `"ctrl + alt + v"`, `"Control+Alt+V"` and `"alt+ctrl+v"` from being three
//! different hotkeys that a user reasonably expects to be one — and 0.7 had a
//! `_canon` function, a lookup table, and a bug where a key that failed
//! canonicalisation simply never matched, silently.
//!
//! Here the modifiers are a set, so order and duplication cannot matter, and
//! the key is an enum, so a key this build cannot bind is a parse error with a
//! message rather than a combination that quietly never fires.
//!
//! # What is deliberately not here
//!
//! Any notion of *registering* one. `core` may not touch the platform, and
//! that is what keeps [`Hotkey::parse`] testable on a machine with no keyboard
//! — which is most machines that run the tests.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::modes::UnknownValue;

/// A key held down to qualify another one.
///
/// Four, and there will not be a fifth: these are what every desktop platform
/// agrees on. `Super` is the Windows key on Windows and the Command key on a
/// Mac, which is why it is not called either.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Modifier {
    /// Control.
    Ctrl,
    /// Alt, or Option.
    Alt,
    /// Shift.
    Shift,
    /// The Windows or Command key.
    Super,
}

impl Modifier {
    /// Every modifier, in the order a combination is written.
    ///
    /// The order matters for display and for nothing else: a set has no order,
    /// so this is what makes `ctrl+alt+v` come out the same way every time
    /// rather than however the set happened to iterate.
    pub const ALL: &'static [Self] = &[Self::Ctrl, Self::Alt, Self::Shift, Self::Super];

    /// The word used in a settings file.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ctrl => "ctrl",
            Self::Alt => "alt",
            Self::Shift => "shift",
            Self::Super => "super",
        }
    }

    /// Read one, forgiving the spellings people actually type.
    ///
    /// # Errors
    ///
    /// [`UnknownValue`] when the word is not a modifier at all.
    pub fn parse(text: &str) -> Result<Self, UnknownValue> {
        match text.trim().to_lowercase().as_str() {
            "ctrl" | "control" | "ctl" => Ok(Self::Ctrl),
            "alt" | "option" | "opt" => Ok(Self::Alt),
            "shift" => Ok(Self::Shift),
            "super" | "win" | "windows" | "cmd" | "command" | "meta" => Ok(Self::Super),
            other => Err(UnknownValue::new(other, &["ctrl", "alt", "shift", "super"])),
        }
    }
}

impl fmt::Display for Modifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every key this build can bind, and its spelling.
///
/// Generated, so the variant, the word in a settings file and the parser are
/// one list. 0.7 kept a table and a set of aliases in different places, and a
/// key missing from one of them produced a hotkey that never fired.
macro_rules! keys {
    ($($variant:ident => $word:literal);+ $(;)?) => {
        /// A key that can be the trigger of a combination.
        ///
        /// Deliberately not "every key a keyboard has". A key this build cannot
        /// bind should be a message when the settings are read, not a
        /// combination that silently never matches.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "lowercase")]
        pub enum Key {
            $(
                #[doc = concat!("The `", $word, "` key.")]
                $variant
            ),+
        }

        impl Key {
            /// Every bindable key, in the order a picker should offer them.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// The word used in a settings file.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $word),+
                }
            }

            /// Read a key from a settings file.
            ///
            /// # Errors
            ///
            /// [`UnknownValue`] when this build cannot bind it.
            pub fn parse(text: &str) -> Result<Self, UnknownValue> {
                let wanted = text.trim().to_lowercase();
                match wanted.as_str() {
                    $($word => Ok(Self::$variant),)+
                    other => Err(UnknownValue::new(other, Self::WORDS)),
                }
            }

            /// Every spelling, for an error message.
            const WORDS: &'static [&'static str] = &[$($word),+];
        }
    };
}

keys! {
    A => "a"; B => "b"; C => "c"; D => "d"; E => "e"; F => "f"; G => "g";
    H => "h"; I => "i"; J => "j"; K => "k"; L => "l"; M => "m"; N => "n";
    O => "o"; P => "p"; Q => "q"; R => "r"; S => "s"; T => "t"; U => "u";
    V => "v"; W => "w"; X => "x"; Y => "y"; Z => "z";
    Digit0 => "0"; Digit1 => "1"; Digit2 => "2"; Digit3 => "3"; Digit4 => "4";
    Digit5 => "5"; Digit6 => "6"; Digit7 => "7"; Digit8 => "8"; Digit9 => "9";
    F1 => "f1"; F2 => "f2"; F3 => "f3"; F4 => "f4"; F5 => "f5"; F6 => "f6";
    F7 => "f7"; F8 => "f8"; F9 => "f9"; F10 => "f10"; F11 => "f11"; F12 => "f12";
    Space => "space"; Enter => "enter"; Tab => "tab"; Backspace => "backspace";
    Escape => "escape"; Insert => "insert"; Delete => "delete";
    Home => "home"; End => "end"; PageUp => "pageup"; PageDown => "pagedown";
    Left => "left"; Right => "right"; Up => "up"; Down => "down";
    Comma => "comma"; Period => "period"; Slash => "slash";
    Semicolon => "semicolon"; Quote => "quote"; Backquote => "backquote";
    Minus => "minus"; Equal => "equal";
    BracketLeft => "bracketleft"; BracketRight => "bracketright";
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A key combination.
///
/// A **set** of modifiers and one key. The set is what makes `alt+ctrl+v` and
/// `ctrl+alt+v` the same hotkey rather than two, without anybody having to
/// remember to sort a string first.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub struct Hotkey {
    modifiers: BTreeSet<Modifier>,
    key: Key,
}

/// Why a combination could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BadHotkey {
    /// There was nothing there.
    #[error("a hotkey needs at least a key")]
    Empty,
    /// A word in it is not a modifier or a key this build knows.
    #[error("{0}")]
    Unknown(#[from] UnknownValue),
    /// It is modifiers and no key.
    ///
    /// Its own case, because it is the mistake people actually make —
    /// `ctrl+alt` looks like a hotkey and cannot be one. 0.7 accepted it and
    /// silently used the last modifier as the trigger key, so the combination
    /// fired on Alt alone.
    #[error("{combination} is modifiers with no key to go with them")]
    NoKey {
        /// What was typed.
        combination: String,
    },
}

impl Hotkey {
    /// A combination of a key and the modifiers held with it.
    ///
    /// Takes anything that can be iterated, so a call site writes `[Ctrl, Alt]`
    /// rather than building a set first -- the set is an implementation detail
    /// of "order does not matter", not something a caller should have to know.
    #[must_use]
    pub fn new<M: IntoIterator<Item = Modifier>>(modifiers: M, key: Key) -> Self {
        Self {
            modifiers: modifiers.into_iter().collect(),
            key,
        }
    }

    /// The modifiers, in the order they are written.
    #[must_use]
    pub fn modifiers(&self) -> Vec<Modifier> {
        Modifier::ALL
            .iter()
            .filter(|one| self.modifiers.contains(one))
            .copied()
            .collect()
    }

    /// The key.
    #[must_use]
    pub const fn key(&self) -> Key {
        self.key
    }

    /// Read a combination such as `ctrl+alt+v`.
    ///
    /// Case, spacing and order are all forgiven, because all three are things
    /// people type differently and none of them means anything.
    ///
    /// # Errors
    ///
    /// [`BadHotkey`] naming what was wrong. Never a silent fallback: a hotkey
    /// that quietly became something else is a hotkey somebody presses and
    /// nothing happens.
    pub fn parse(text: &str) -> Result<Self, BadHotkey> {
        let parts: Vec<&str> = text
            .split('+')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();
        let Some((last, first)) = parts.split_last() else {
            return Err(BadHotkey::Empty);
        };

        let mut modifiers = BTreeSet::new();
        for part in first {
            modifiers.insert(Modifier::parse(part)?);
        }

        // The last part is the key. If it parses as a modifier instead, this is
        // `ctrl+alt` -- which 0.7 accepted and then fired on Alt alone.
        match Key::parse(last) {
            Ok(key) => Ok(Self { modifiers, key }),
            Err(unknown) => {
                if Modifier::parse(last).is_ok() {
                    Err(BadHotkey::NoKey {
                        combination: text.trim().to_owned(),
                    })
                } else {
                    Err(BadHotkey::Unknown(unknown))
                }
            }
        }
    }
}

impl fmt::Display for Hotkey {
    /// Written the way a settings file spells it, and the way the window shows
    /// it. One spelling, so what somebody reads back is what they typed.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for one in self.modifiers() {
            write!(f, "{one}+")?;
        }
        write!(f, "{}", self.key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ordinary_case() {
        let combination = Hotkey::parse("ctrl+alt+v").expect("a hotkey");
        assert_eq!(combination.key(), Key::V);
        assert_eq!(combination.modifiers(), vec![Modifier::Ctrl, Modifier::Alt]);
        assert_eq!(combination.to_string(), "ctrl+alt+v");
    }

    /// The reason the modifiers are a set. All four of these are the same
    /// hotkey, and a string comparison would make them four.
    #[test]
    fn order_case_and_spacing_do_not_make_a_different_hotkey() {
        let spellings = [
            "ctrl+alt+v",
            "alt+ctrl+v",
            "Control + Alt + V",
            "CTRL+ALT+V",
        ];
        let first = Hotkey::parse(spellings[0]).expect("a hotkey");
        for spelling in spellings {
            assert_eq!(
                Hotkey::parse(spelling).expect(spelling),
                first,
                "{spelling}"
            );
        }
    }

    /// The same property from the other side: what is written out reads back
    /// as the same value, for every key this build has.
    #[test]
    fn every_hotkey_reads_back_as_itself() {
        for key in Key::ALL {
            let combination = Hotkey::new([Modifier::Ctrl, Modifier::Shift], *key);
            let written = combination.to_string();
            assert_eq!(
                Hotkey::parse(&written).expect(&written),
                combination,
                "{written}"
            );
        }
    }

    /// The 0.7 bug, as a test. `ctrl+alt` looks like a hotkey; 0.7 used the
    /// last modifier as the trigger, so it fired on Alt alone.
    #[test]
    fn modifiers_with_no_key_are_refused_rather_than_guessed() {
        let refused = Hotkey::parse("ctrl+alt").expect_err("that is not a hotkey");
        assert!(matches!(refused, BadHotkey::NoKey { .. }), "{refused:?}");
        assert!(refused.to_string().contains("no key"), "{refused}");
    }

    #[test]
    fn nothing_is_not_a_hotkey() {
        assert_eq!(Hotkey::parse("").expect_err("empty"), BadHotkey::Empty);
        assert_eq!(Hotkey::parse("  + ").expect_err("empty"), BadHotkey::Empty);
    }

    /// A key this build cannot bind has to say so when the settings are read.
    /// The alternative is a combination that never fires and never explains.
    #[test]
    fn a_key_this_build_cannot_bind_says_so() {
        let refused = Hotkey::parse("ctrl+scrolllock").expect_err("not bindable");
        assert!(matches!(refused, BadHotkey::Unknown(_)), "{refused:?}");
        assert!(refused.to_string().contains("scrolllock"), "{refused}");
    }

    /// A bare key with no modifiers is legal. F8 is a perfectly good
    /// push-to-talk key and plenty of people use one.
    #[test]
    fn a_key_on_its_own_is_a_hotkey() {
        let combination = Hotkey::parse("f8").expect("a hotkey");
        assert!(combination.modifiers().is_empty());
        assert_eq!(combination.key(), Key::F8);
        assert_eq!(combination.to_string(), "f8");
    }

    /// Repeating a modifier is somebody being careless, not a different
    /// hotkey. A set has nowhere to put the second one.
    #[test]
    fn a_repeated_modifier_changes_nothing() {
        assert_eq!(
            Hotkey::parse("ctrl+ctrl+v").expect("a hotkey"),
            Hotkey::parse("ctrl+v").expect("a hotkey")
        );
    }
}
