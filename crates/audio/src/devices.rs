//! Which microphones and speakers are here, and which one the settings mean.
//!
//! # The bug this module exists to not have
//!
//! 0.7's `devices.py:200-215` matched a saved device name exactly, and when
//! that failed it **fell through to a substring match** and took whichever
//! candidate sorted first. "Speakers" on a machine with three things called
//! Speakers bound to a coin toss the user never saw being flipped — and an
//! ordinal past the end of the list quietly used the first entry too.
//!
//! Here a name that does not match exactly is a fault that lists what is
//! actually present. Guessing is the failure; a list of eight device names is
//! not.

use std::fmt;

use cpal::traits::{DeviceTrait as _, HostTrait as _};

/// Which way audio is going.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// A microphone.
    Input,
    /// A speaker, or a virtual cable.
    Output,
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Input => "input",
            Self::Output => "output",
        })
    }
}

/// Which device the settings ask for.
///
/// An enum rather than a string that is sometimes empty. `""` meaning "the
/// default" is the kind of ambiguity that made 0.7's resolution a chain of
/// three fallbacks, each of which could silently pick something else.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Chosen {
    /// Whatever the operating system considers the default.
    #[default]
    System,
    /// This device, by the name it reports.
    Named(String),
}

impl Chosen {
    /// What a settings file's device field means.
    ///
    /// Absent or empty is [`Chosen::System`], which is the honest reading of
    /// both: nobody has picked one.
    #[must_use]
    pub fn from_setting(name: Option<&str>) -> Self {
        name.map(str::trim)
            .filter(|text| !text.is_empty())
            .map_or(Self::System, |text| Self::Named(text.to_owned()))
    }
}

impl fmt::Display for Chosen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::System => f.write_str("the system default"),
            Self::Named(ref name) => write!(f, "{name:?}"),
        }
    }
}

/// One device that is present right now.
///
/// Holds the `cpal` handle, so it is a thing that can be opened rather than a
/// name that might still match something when somebody gets round to it.
#[derive(Clone)]
#[non_exhaustive]
pub struct Present {
    name: String,
    /// True when the operating system considers this the default.
    default: bool,
    handle: cpal::Device,
}

impl fmt::Debug for Present {
    /// `cpal::Device` has no useful `Debug`, and printing a handle helps
    /// nobody. The name and whether it is the default is the whole story.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Present")
            .field("name", &self.name)
            .field("default", &self.default)
            .finish_non_exhaustive()
    }
}

impl Present {
    /// One listed device. Private: a `Present` is something [`Devices::list`]
    /// found, never something a caller asserts is there.
    const fn new(name: String, is_default: bool, handle: cpal::Device) -> Self {
        Self {
            name,
            default: is_default,
            handle,
        }
    }

    /// The name the operating system reports, which is what a settings file
    /// stores.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether this is the system default.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.default
    }

    /// The handle, for opening a stream.
    #[must_use]
    pub const fn handle(&self) -> &cpal::Device {
        &self.handle
    }
}

/// Why a device could not be found or listed.
#[derive(Debug, thiserror::Error)]
pub enum DeviceFault {
    /// The audio system itself would not answer.
    #[error("the {direction} devices cannot be listed: {why}")]
    CannotList {
        /// Which way.
        direction: Direction,
        /// What `cpal` said.
        why: String,
    },
    /// There are none at all.
    #[error("this machine has no {direction} devices")]
    NoneAtAll {
        /// Which way.
        direction: Direction,
    },
    /// The named one is not here.
    ///
    /// The message lists what *is*, because "device not found" alone leaves
    /// somebody guessing at a name they cannot see. Deliberately **not** a
    /// substring match onto something similar: that is 0.7's coin toss.
    #[error(
        "no {direction} device is named {wanted}. Present: {}",
        .present.join(", ")
    )]
    NotHere {
        /// Which way.
        direction: Direction,
        /// What was asked for.
        wanted: String,
        /// What is actually here.
        present: Vec<String>,
    },
}

/// Every device that is here, one direction at a time.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Devices {
    direction: Direction,
    present: Vec<Present>,
}

impl Devices {
    /// List what is here.
    ///
    /// # Errors
    ///
    /// [`DeviceFault::CannotList`] when the audio system will not answer, or
    /// [`DeviceFault::NoneAtAll`] when there genuinely are none — which is a
    /// real state on a server and worth saying plainly.
    pub fn list(direction: Direction) -> Result<Self, DeviceFault> {
        let host = cpal::default_host();
        let refused = |why: cpal::Error| DeviceFault::CannotList {
            direction,
            why: why.to_string(),
        };

        let default = match direction {
            Direction::Input => host.default_input_device(),
            Direction::Output => host.default_output_device(),
        }
        .and_then(|device| device.description().ok())
        .map(|description| description.name().to_owned());

        let found: Vec<cpal::Device> = match direction {
            Direction::Input => host.input_devices().map_err(refused)?.collect(),
            Direction::Output => host.output_devices().map_err(refused)?.collect(),
        };

        let mut present = Vec::with_capacity(found.len());
        for handle in found {
            // A device that will not describe itself is skipped rather than
            // listed as "unknown": there is nothing a user could do with an
            // entry they cannot recognise, and it would be indistinguishable
            // from the next one.
            let Ok(description) = handle.description() else {
                tracing::warn!(?direction, "an audio device would not describe itself");
                continue;
            };
            let name = description.name().to_owned();
            let is_default = default.as_deref() == Some(name.as_str());
            present.push(Present::new(name, is_default, handle));
        }

        if present.is_empty() {
            return Err(DeviceFault::NoneAtAll { direction });
        }
        tracing::debug!(?direction, count = present.len(), "devices listed");
        Ok(Self::found(direction, present))
    }

    /// The one place this type is built, literal and all.
    const fn found(direction: Direction, present: Vec<Present>) -> Self {
        Self { direction, present }
    }

    /// Everything that is here.
    #[must_use]
    pub fn present(&self) -> &[Present] {
        &self.present
    }

    /// Which way these go.
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.direction
    }

    /// The one the settings mean.
    ///
    /// **Exact names only.** A name that does not match is a fault listing what
    /// is present, not a substring search that lands somewhere plausible — see
    /// the module documentation for what that cost.
    ///
    /// # Errors
    ///
    /// [`DeviceFault::NotHere`] naming what was wanted and what is present.
    pub fn resolve(&self, wanted: &Chosen) -> Result<&Present, DeviceFault> {
        pick(
            self.present
                .iter()
                .map(|one| (one.name(), one.is_default())),
            wanted,
        )
        .and_then(|index| self.present.get(index))
        .ok_or_else(|| self.nothing_matched(wanted))
    }

    /// What to say when [`Devices::resolve`] picked nothing.
    ///
    /// Two different failures and they are not interchangeable: nothing here
    /// at all is the machine, and a name nothing answers to is the settings
    /// file — so that one lists what *is* here.
    fn nothing_matched(&self, wanted: &Chosen) -> DeviceFault {
        match *wanted {
            Chosen::System => DeviceFault::NoneAtAll {
                direction: self.direction,
            },
            Chosen::Named(ref name) => DeviceFault::NotHere {
                direction: self.direction,
                wanted: name.clone(),
                present: self
                    .present
                    .iter()
                    .map(|one| one.name().to_owned())
                    .collect(),
            },
        }
    }

    /// Whether a named device is here.
    ///
    /// A query, and it does not open anything. Used by the interface to grey
    /// out a saved choice that has been unplugged, which is a different thing
    /// from failing when somebody presses the key.
    #[must_use]
    pub fn holds(&self, name: &str) -> bool {
        self.present.iter().any(|one| one.name() == name)
    }
}

/// Which entry a setting picks, as an index into the list it was given.
///
/// The rule on its own, over nothing but names and which one the system calls
/// the default. Separate from [`Devices::resolve`] because a `cpal` handle has
/// no bearing on the decision, and because a rule that can only be exercised
/// by whatever happens to be plugged into this machine is a rule with no test
/// — which is how 0.7 shipped the coin toss in the module documentation.
///
/// [`Chosen::System`] prefers the device the system marks, and falls back to
/// the first one: a machine with devices but no default is a real state, and
/// refusing to open anything there would be worse than opening the first.
/// [`Chosen::Named`] is exact, and matches nothing else.
fn pick<'name, I>(entries: I, wanted: &Chosen) -> Option<usize>
where
    I: Iterator<Item = (&'name str, bool)>,
{
    let mut entries = entries.enumerate();
    match *wanted {
        Chosen::System => {
            let mut first = None;
            for (index, (_name, is_default)) in entries {
                if is_default {
                    return Some(index);
                }
                if first.is_none() {
                    first = Some(index);
                }
            }
            first
        }
        Chosen::Named(ref name) => entries
            .find(|&(_index, (candidate, _is_default))| candidate == name)
            .map(|(index, _entry)| index),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty setting is "nobody has chosen", not a device named "".
    #[test]
    fn an_empty_setting_means_the_default() {
        assert_eq!(Chosen::from_setting(None), Chosen::System);
        assert_eq!(Chosen::from_setting(Some("")), Chosen::System);
        assert_eq!(Chosen::from_setting(Some("   ")), Chosen::System);
        assert_eq!(
            Chosen::from_setting(Some(" Microphone (USB) ")),
            Chosen::Named("Microphone (USB)".to_owned())
        );
    }

    /// The 0.7 bug, as a message. "device not found" alone leaves somebody
    /// guessing at a name they cannot see, so the alternative to guessing on
    /// their behalf is showing them the list.
    #[test]
    fn a_missing_device_lists_what_is_actually_here() {
        let fault = DeviceFault::NotHere {
            direction: Direction::Output,
            wanted: "Speakers".to_owned(),
            present: vec![
                "Speakers (Realtek)".to_owned(),
                "CABLE Input (VB-Audio)".to_owned(),
            ],
        };
        let said = fault.to_string();
        assert!(said.contains("Speakers (Realtek)"), "{said}");
        assert!(said.contains("CABLE Input"), "{said}");
        assert!(
            !said.contains("using"),
            "it must not have substituted something: {said}"
        );
    }

    #[test]
    fn a_machine_with_no_devices_says_so_plainly() {
        let fault = DeviceFault::NoneAtAll {
            direction: Direction::Input,
        };
        assert_eq!(fault.to_string(), "this machine has no input devices");
    }

    /// Three plausible devices, the middle one marked as the system default.
    ///
    /// Written down rather than listed off this machine: the rule is about
    /// names, and a test that asks the machine what it has is a test whose
    /// meaning changes when somebody plugs in a headset.
    fn three() -> [(&'static str, bool); 3] {
        [
            ("Speakers (Realtek)", false),
            ("CABLE Input (VB-Audio Virtual Cable)", true),
            ("Speakers (Echo Dot)", false),
        ]
    }

    fn choosing(from: &[(&str, bool)], wanted: &Chosen) -> Option<usize> {
        pick(from.iter().copied(), wanted)
    }

    /// The default is what the system says it is, not what sorts first.
    #[test]
    fn the_system_default_is_the_one_the_system_marked() {
        assert_eq!(choosing(&three(), &Chosen::System), Some(1));
    }

    /// A machine can have devices and no default. Opening the first is better
    /// than refusing to open anything, and it is what `resolve` promises.
    #[test]
    fn with_nothing_marked_the_first_device_is_used() {
        let unmarked = [
            ("Speakers (Realtek)", false),
            ("Speakers (Echo Dot)", false),
        ];
        assert_eq!(choosing(&unmarked, &Chosen::System), Some(0));
        assert_eq!(choosing(&[], &Chosen::System), None, "nothing to pick");
    }

    /// An exact name beats the default: somebody who chose a device chose it.
    #[test]
    fn a_named_device_wins_over_the_default() {
        let asked = Chosen::Named("Speakers (Echo Dot)".to_owned());
        assert_eq!(choosing(&three(), &asked), Some(2));
    }

    /// The 0.7 coin toss, as a test. "Speakers" is a prefix of two entries and
    /// a case-insensitive match for a third; none of that is a match.
    #[test]
    fn a_name_nothing_has_never_resolves() {
        for text in [
            "Speakers",
            "speakers (realtek)",
            "Realtek",
            "Speakers (Realtek) ",
            "",
        ] {
            let asked = Chosen::Named(text.to_owned());
            assert_eq!(
                choosing(&three(), &asked),
                None,
                "{text:?} was matched to something"
            );
        }
    }

    /// And a miss is the fault that lists what is here, not the other one.
    #[test]
    fn a_miss_and_an_empty_machine_are_different_faults() {
        let nothing = Devices::found(Direction::Output, Vec::new());
        assert!(matches!(
            nothing.nothing_matched(&Chosen::System),
            DeviceFault::NoneAtAll { .. }
        ));
        let missing = Chosen::Named("Speakers".to_owned());
        assert!(matches!(
            nothing.nothing_matched(&missing),
            DeviceFault::NotHere { .. }
        ));
    }
}
