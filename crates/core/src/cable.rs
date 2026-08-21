//! Recognising a virtual audio cable among ordinary devices.
//!
//! # What the cable is for
//!
//! `Voice2TTS` speaks into a device, and the person on the other end of a call
//! hears it because that device is the *playback* half of a loop whose
//! *recording* half is what their chat program is listening to. Choose the
//! wrong one and everything works perfectly and nobody hears anything — which
//! is the single most common thing anybody has ever asked about this app.
//!
//! # Why this is name matching, and why that is not as bad as it sounds
//!
//! There is no flag on an audio endpoint that says "I am a loop". Windows
//! cannot tell you; neither can `PipeWire`. What there *is* is a small set of
//! products people actually install, each of which names its endpoints
//! predictably. So this is a list of names, and it is honest about being one.
//!
//! What keeps it from being a guess is the second half: a candidate is only
//! believed when a **recording** endpoint from the same driver exists to pair
//! with it. 0.7 learned that the hard way — NVIDIA's virtual audio and several
//! game-streaming sinks look exactly like cables by name and are render-only,
//! so speech went into them and could never come back out.
//!
//! # Nothing here touches a device
//!
//! It takes names and returns names. That is what makes it testable on a
//! machine with no sound card, which is what 0.7's equivalent was not.

use std::fmt;

/// A product whose endpoints form a loop.
///
/// Ordered by how much they should be preferred: a plain cable is a cable, and
/// a mixer is a mixer whose routing the user controls. Given both, the cable is
/// the safer default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    /// `VB-Audio`'s `VB-CABLE`, and its A/B/C/D variants. The usual answer.
    VbCable,
    /// `VB-Audio`'s `Hi-Fi Cable`.
    HiFiCable,
    /// A `PipeWire` or `PulseAudio` null sink, which is what Linux gets.
    NullSink,
    /// `VoiceMeeter`'s virtual inputs and outputs.
    VoiceMeeter,
    /// `VB-Audio Matrix`, which is a router with many channels.
    Matrix,
    /// `Synchronous Audio Router`.
    Sar,
}

impl Family {
    /// Every family, best first.
    pub const ALL: &'static [Self] = &[
        Self::VbCable,
        Self::HiFiCable,
        Self::NullSink,
        Self::VoiceMeeter,
        Self::Matrix,
        Self::Sar,
    ];

    /// The name to show a person.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VbCable => "VB-CABLE",
            Self::HiFiCable => "Hi-Fi Cable",
            Self::NullSink => "a virtual sink",
            Self::VoiceMeeter => "VoiceMeeter",
            Self::Matrix => "VB-Audio Matrix",
            Self::Sar => "Synchronous Audio Router",
        }
    }

    /// Whether a device of this family carries audio wherever it is sent, or
    /// wherever the user has routed it.
    ///
    /// A mixer's endpoints are ports, not a loop: which recording device
    /// carries what is played into one is the user's routing rather than a
    /// property of the names. So a mixer is never *certain*, however well it
    /// pairs — and saying so is the difference between a suggestion and a
    /// claim.
    #[must_use]
    pub const fn is_a_loop(self) -> bool {
        match self {
            Self::VbCable | Self::HiFiCable | Self::NullSink => true,
            Self::VoiceMeeter | Self::Matrix | Self::Sar => false,
        }
    }

    /// The words that identify one, all lowercase.
    const fn hints(self) -> &'static [&'static str] {
        match self {
            Self::VbCable => &[
                "cable input",
                "cable output",
                "vb-cable",
                "cable-a",
                "cable-b",
                "cable-c",
                "cable-d",
            ],
            Self::HiFiCable => &["hi-fi cable"],
            Self::NullSink => &["null sink", "virtual sink", "voice2tts"],
            Self::VoiceMeeter => &["voicemeeter"],
            Self::Matrix => &["vbmatrix", "vb-audio matrix", "vaio"],
            Self::Sar => &["synchronous audio router"],
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How sure we are that this pair is a loop.
///
/// Three states, not a bool, because the middle one is the interesting one and
/// 0.7 collapsed it: a mixer that pairs perfectly by name is still a mixer, and
/// telling somebody it will work when it depends on their routing is worse than
/// telling them to check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sureness {
    /// A cable, paired by name, from a product that loops unconditionally.
    Certain,
    /// It pairs, but whether it carries audio is the user's routing.
    Likely,
    /// A playback endpoint that looks like a cable, with no recording half.
    ///
    /// Not offered as a cable at all. Kept as a value because "it is there and
    /// it will swallow your speech" is worth saying.
    OneWay,
}

/// A virtual cable: what to speak into, and what to listen on.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Cable {
    family: Family,
    speak_into: String,
    heard_on: Option<String>,
    sureness: Sureness,
}

impl Cable {
    /// The product.
    #[must_use]
    pub const fn family(&self) -> Family {
        self.family
    }

    /// The playback endpoint: what `Voice2TTS` should be set to speak into.
    #[must_use]
    pub fn speak_into(&self) -> &str {
        &self.speak_into
    }

    /// The recording endpoint: what the chat program should be listening to.
    ///
    /// `None` for a render-only device, which is not a cable at all.
    #[must_use]
    pub fn heard_on(&self) -> Option<&str> {
        self.heard_on.as_deref()
    }

    /// How sure we are.
    #[must_use]
    pub const fn sureness(&self) -> Sureness {
        self.sureness
    }

    /// A sentence for the window.
    #[must_use]
    pub fn describe(&self) -> String {
        match (self.sureness, self.heard_on.as_deref()) {
            (Sureness::Certain, Some(heard)) => format!(
                "{} — speak into {:?}, and point your chat program at {:?}.",
                self.family, self.speak_into, heard
            ),
            (Sureness::Likely, Some(heard)) => format!(
                "{} — speak into {:?}, and {:?} is probably where it comes back. \
                 It is a router, so that depends on how you have it set up.",
                self.family, self.speak_into, heard
            ),
            (Sureness::OneWay, _) | (Sureness::Certain | Sureness::Likely, None) => {
                format!(
                    "{:?} looks like {} but has no recording half on this machine, \
                 so anything spoken into it cannot come back out.",
                    self.speak_into, self.family
                )
            }
        }
    }
}

/// Which family a device name belongs to, if any.
#[must_use]
pub fn recognise(name: &str) -> Option<Family> {
    let lowered = name.to_lowercase();
    Family::ALL
        .iter()
        .find(|family| family.hints().iter().any(|hint| lowered.contains(hint)))
        .copied()
}

/// Every virtual cable these devices offer, best first.
///
/// Takes names because that is all it needs, which is what makes it testable
/// without a sound card. `outputs` are playback endpoints and `inputs` are
/// recording ones, exactly as the system reports them.
#[must_use]
pub fn cables(outputs: &[String], inputs: &[String]) -> Vec<Cable> {
    let mut found: Vec<Cable> = outputs.iter().filter_map(|out| one(out, inputs)).collect();
    // Best first: family, then the channel number, then the name. A machine
    // with eight Matrix channels should default to channel 1 rather than to
    // whichever one the system happened to enumerate first.
    found.sort_by(|left, right| {
        left.family
            .cmp(&right.family)
            .then_with(|| channel(&left.speak_into).cmp(&channel(&right.speak_into)))
            .then_with(|| left.speak_into.cmp(&right.speak_into))
    });
    found
}

/// One playback endpoint, if it is a cable.
fn one(out: &str, inputs: &[String]) -> Option<Cable> {
    let family = recognise(out)?;
    let partner = pair(out, inputs);
    let sureness = match partner {
        None => Sureness::OneWay,
        Some(_) if family.is_a_loop() => Sureness::Certain,
        Some(_) => Sureness::Likely,
    };
    Some(Cable {
        family,
        speak_into: out.to_owned(),
        heard_on: partner,
        sureness,
    })
}

/// The recording endpoint that goes with a playback one.
///
/// Every one of these rules came from a real machine. `CABLE Input` pairs with
/// `CABLE Output`; `VBMatrix In 3` with `VBMatrix Out 3`; and a device with a
/// channel number pairs only with the *same* number, because the wrong channel
/// is the failure that looks exactly like success.
fn pair(out: &str, inputs: &[String]) -> Option<String> {
    let lowered = out.to_lowercase();

    // The two renames that cover every product seen so far. Tried in order,
    // and both are exact matches -- a near miss here is a wrong answer, and a
    // wrong answer is speech going somewhere nobody is listening.
    for guess in [
        lowered.replace("input", "output"),
        lowered.replace(" in ", " out "),
    ] {
        if guess == lowered {
            continue;
        }
        if let Some(exact) = inputs.iter().find(|one| one.to_lowercase() == guess) {
            return Some(exact.clone());
        }
    }

    // Failing that, the same family and the same channel. Same family alone is
    // not enough: `VBMatrix Out 5` is not where `VBMatrix In 3` comes back.
    let family = recognise(out)?;
    let wanted = channel(out);
    inputs
        .iter()
        .find(|one| recognise(one) == Some(family) && channel(one) == wanted)
        .cloned()
}

/// The channel number in a name, or zero.
///
/// `VBMatrix Out 3` is 3. Names with no number are all zero, which puts them
/// first and is right: a product with one channel does not number it.
fn channel(name: &str) -> u32 {
    name.split(|character: char| !character.is_ascii_digit())
        .rfind(|part| !part.is_empty())
        .and_then(|digits| digits.parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(names: &[&str]) -> Vec<String> {
        names.iter().map(|one| (*one).to_owned()).collect()
    }

    #[test]
    fn the_usual_answer_is_recognised_and_paired() {
        let found = cables(
            &named(
                ["CABLE Input (VB-Audio Virtual Cable)", "Speakers (Realtek)"].as_slice(),
            ),
            &named(
                ["CABLE Output (VB-Audio Virtual Cable)", "Microphone (USB)"].as_slice(),
            ),
        );
        assert_eq!(found.len(), 1, "{found:?}");
        let cable = found.first().expect("one cable");
        assert_eq!(cable.family(), Family::VbCable);
        assert_eq!(cable.sureness(), Sureness::Certain);
        assert_eq!(
            cable.heard_on(),
            Some("CABLE Output (VB-Audio Virtual Cable)")
        );
    }

    /// The 0.7 lesson. NVIDIA's virtual audio and several game-streaming sinks
    /// look like cables by name and have no recording half, so speech goes into
    /// them and can never come back out.
    #[test]
    fn a_device_with_no_recording_half_is_not_offered_as_working() {
        let found = cables(
            &named(["CABLE Input (Some Render-Only Thing)"].as_slice()),
            &named(["Microphone (USB)"].as_slice()),
        );
        let cable = found.first().expect("it is still reported");
        assert_eq!(cable.sureness(), Sureness::OneWay);
        assert_eq!(cable.heard_on(), None);
        assert!(
            cable.describe().contains("cannot come back out"),
            "{}",
            cable.describe()
        );
    }

    /// The wrong channel is the failure that looks exactly like success:
    /// everything works, and the audio arrives somewhere nobody is listening.
    #[test]
    fn a_channel_pairs_only_with_its_own_number() {
        let found = cables(
            &named(["VBMatrix In 3 (VB-Audio Matrix VAIO)"].as_slice()),
            &named(
                [
                    "VBMatrix Out 5 (VB-Audio Matrix VAIO)",
                    "VBMatrix Out 3 (VB-Audio Matrix VAIO)",
                ]
                .as_slice(),
            ),
        );
        let cable = found.first().expect("one cable");
        assert_eq!(
            cable.heard_on(),
            Some("VBMatrix Out 3 (VB-Audio Matrix VAIO)"),
            "it paired with the wrong channel"
        );
    }

    /// A router is never certain: its endpoints are ports, and what comes back
    /// out of which is the user's routing rather than a property of the names.
    #[test]
    fn a_router_is_likely_and_never_certain() {
        let found = cables(
            &named(["VBMatrix In 1 (VB-Audio Matrix VAIO)"].as_slice()),
            &named(["VBMatrix Out 1 (VB-Audio Matrix VAIO)"].as_slice()),
        );
        let cable = found.first().expect("one cable");
        assert_eq!(cable.sureness(), Sureness::Likely);
        assert!(cable.describe().contains("router"), "{}", cable.describe());
    }

    /// A machine with many channels defaults to the first, not to whichever
    /// the system happened to enumerate first.
    #[test]
    fn channels_are_offered_in_order() {
        let found = cables(
            &named(
                [
                    "VBMatrix In 8 (VB-Audio Matrix VAIO)",
                    "VBMatrix In 1 (VB-Audio Matrix VAIO)",
                    "VBMatrix In 4 (VB-Audio Matrix VAIO)",
                ]
                .as_slice(),
            ),
            &named(
                [
                    "VBMatrix Out 1 (VB-Audio Matrix VAIO)",
                    "VBMatrix Out 4 (VB-Audio Matrix VAIO)",
                    "VBMatrix Out 8 (VB-Audio Matrix VAIO)",
                ]
                .as_slice(),
            ),
        );
        let first = found.first().expect("some cables");
        assert!(first.speak_into().contains(" In 1 "), "{found:?}");
    }

    /// A cable beats a mixer when a machine has both, because a cable is a
    /// loop unconditionally and a mixer is whatever it was set up to be.
    #[test]
    fn a_cable_is_preferred_to_a_mixer() {
        let found = cables(
            &named(
                [
                    "VBMatrix In 1 (VB-Audio Matrix VAIO)",
                    "CABLE Input (VB-Audio Virtual Cable)",
                ]
                .as_slice(),
            ),
            &named(
                [
                    "VBMatrix Out 1 (VB-Audio Matrix VAIO)",
                    "CABLE Output (VB-Audio Virtual Cable)",
                ]
                .as_slice(),
            ),
        );
        assert_eq!(
            found.first().map(Cable::family),
            Some(Family::VbCable),
            "{found:?}"
        );
    }

    /// An ordinary machine with no cable produces no cables, and no advice
    /// about one that is not there.
    #[test]
    fn a_machine_with_no_cable_offers_none() {
        let found = cables(
            &named(["Speakers (Realtek)", "Headphones"].as_slice()),
            &named(["Microphone (USB)"].as_slice()),
        );
        assert!(found.is_empty(), "{found:?}");
    }
}
