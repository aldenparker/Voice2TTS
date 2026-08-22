//! Noticing a microphone that is delivering nothing at all.
//!
//! # Digital silence is not quiet
//!
//! A room is never silent. A real microphone in an empty room still delivers a
//! floor of noise — a fan, a fridge, the amplifier itself. Samples that are
//! **exactly zero**, second after second, do not come from a quiet room. They
//! come from a muted device, a level set to zero, a physical mute switch, or a
//! virtual cable nobody is feeding.
//!
//! That distinction is worth a great deal, because from inside the app the two
//! look identical: the detector finds no speech, nothing is recognised, and the
//! window sits there saying "listening" for as long as somebody keeps talking.
//! It is the single most demoralising failure this app has, and it has a
//! one-line diagnosis nobody was making.
//!
//! Found while proving the loopback check on the development machine: the
//! microphone in the settings had been muted at the hardware switch, and
//! everything in the app was working perfectly.
//!
//! # Why it is here rather than in the capture code
//!
//! Because it is a rule about numbers and time, and it should be testable
//! without a sound card. The audio path counts; this decides.

use std::time::Duration;

/// How long a run of exact zeros has to be before it is worth saying.
///
/// Three seconds. Long enough that a gap between buffers, a device changing
/// format, or the first moment after opening cannot trip it; short enough that
/// somebody who has just started talking finds out before they finish a
/// sentence.
const LONG_ENOUGH: Duration = Duration::from_secs(3);

/// Watches for a microphone that is delivering exact zeros.
///
/// Fed every window the listener sees. Says once, not every window — an
/// interface that repeats the same warning ten times a second is one nobody
/// reads.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct Watch {
    /// How much exactly-zero audio has arrived in a row.
    dead_for: Duration,
    /// Whether this run has already been reported.
    said: bool,
}

/// What the watch makes of the audio so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hearing {
    /// Something is arriving. Nothing to say.
    Something,
    /// Exact zeros have been arriving long enough to be worth reporting, and
    /// this has not been said yet.
    NothingAtAll,
    /// Still nothing, and it has already been said once.
    StillNothing,
    /// Sound is arriving again after [`Hearing::NothingAtAll`] was said.
    ///
    /// Said once, like the warning it retracts. A dead-microphone warning
    /// that cannot be withdrawn is a warning that stays on screen after the
    /// person has fixed the device — which teaches them the panel lies.
    SomethingAgain,
}

impl Watch {
    /// A fresh watch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dead_for: Duration::ZERO,
            said: false,
        }
    }

    /// Take one window of audio and say what to make of it.
    ///
    /// `length` is how long the window is, so this does not need to know the
    /// sample rate — which is what keeps it a rule about time rather than one
    /// about a particular device.
    pub fn heard(&mut self, samples: &[f32], length: Duration) -> Hearing {
        // Exactly zero, not "close to zero". A quiet room is not silent, and
        // treating a quiet room as a fault is how a warning becomes noise that
        // people learn to ignore.
        if samples.iter().any(|one| *one != 0.0) {
            self.dead_for = Duration::ZERO;
            // The retraction is owed exactly when the warning was given.
            let was_said = std::mem::take(&mut self.said);
            return if was_said {
                Hearing::SomethingAgain
            } else {
                Hearing::Something
            };
        }

        self.dead_for = self.dead_for.saturating_add(length);
        if self.dead_for < LONG_ENOUGH {
            return Hearing::Something;
        }
        if self.said {
            return Hearing::StillNothing;
        }
        self.said = true;
        Hearing::NothingAtAll
    }

    /// How long nothing at all has been arriving.
    #[must_use]
    pub const fn dead_for(&self) -> Duration {
        self.dead_for
    }

    /// The sentence to show somebody.
    ///
    /// Names the three things it actually is, in the order they are worth
    /// checking. "No audio detected" on its own leaves somebody nowhere.
    #[must_use]
    pub fn describe(device: &str) -> String {
        format!(
            "{device} is delivering complete silence — not a quiet room, exact \
             zeros. Check the mute switch on the device, then its level in the \
             system sound settings, then whether another program has taken it."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Duration = Duration::from_millis(32);

    fn quiet_room() -> Vec<f32> {
        // A noise floor: tiny, and not zero. This is what a working microphone
        // in an empty room produces, and it must never be reported as a fault.
        (0_u32..512)
            .map(|at| if at % 7_u32 == 0 { 0.0001 } else { -0.0001 })
            .collect()
    }

    #[test]
    fn a_quiet_room_is_not_a_fault() {
        let mut watch = Watch::new();
        for _second in 0_u32..300 {
            assert_eq!(
                watch.heard(&quiet_room(), WINDOW),
                Hearing::Something,
                "a noise floor was reported as silence"
            );
        }
        assert_eq!(watch.dead_for(), Duration::ZERO);
    }

    /// The retraction. A microphone that comes back must be reported back,
    /// once — a warning nobody can withdraw outlives the fault it describes.
    #[test]
    fn sound_returning_after_silence_is_reported_once() {
        let mut watch = Watch::new();
        let dead = [0.0_f32; 512];
        let mut reported = false;
        for _window in 0_u32..400 {
            if watch.heard(&dead, WINDOW) == Hearing::NothingAtAll {
                reported = true;
                break;
            }
        }
        assert!(reported, "the silence was never reported");

        assert_eq!(
            watch.heard(&quiet_room(), WINDOW),
            Hearing::SomethingAgain,
            "the warning was not withdrawn when sound returned"
        );
        assert_eq!(
            watch.heard(&quiet_room(), WINDOW),
            Hearing::Something,
            "withdrawn twice"
        );
        // And silence without a prior warning withdraws nothing.
        let mut fresh = Watch::new();
        assert_eq!(fresh.heard(&quiet_room(), WINDOW), Hearing::Something);
    }

    /// The finding this module exists for, as a test.
    #[test]
    fn exact_zeros_are_reported_once_they_have_gone_on_long_enough() {
        let mut watch = Watch::new();
        let dead = [0.0_f32; 512];

        // Not immediately: a gap between buffers is not a muted microphone.
        assert_eq!(watch.heard(&dead, WINDOW), Hearing::Something);
        let mut said = Hearing::Something;
        for _window in 0_u32..200 {
            let now = watch.heard(&dead, WINDOW);
            if now != Hearing::Something {
                said = now;
                break;
            }
        }
        assert_eq!(said, Hearing::NothingAtAll);
        assert!(watch.dead_for() >= LONG_ENOUGH);
    }

    /// Said once. A warning repeated thirty times a second is one people learn
    /// to ignore, which is worse than not having it.
    #[test]
    fn it_is_not_said_twice() {
        let mut watch = Watch::new();
        let dead = [0.0_f32; 512];
        let mut announced = 0_u32;
        for _window in 0_u32..500 {
            if watch.heard(&dead, WINDOW) == Hearing::NothingAtAll {
                announced = announced.saturating_add(1);
            }
        }
        assert_eq!(announced, 1, "it was announced {announced} times");
    }

    /// And it says it again if the microphone comes back and dies a second
    /// time — that is a different event, and somebody plugging things in
    /// deserves to be told which attempt worked.
    #[test]
    fn coming_back_and_dying_again_is_said_again() {
        let mut watch = Watch::new();
        let dead = [0.0_f32; 512];
        let mut announced = 0_u32;
        for round in 0_u32..2 {
            let _alive = watch.heard(&quiet_room(), WINDOW);
            for _window in 0_u32..200 {
                if watch.heard(&dead, WINDOW) == Hearing::NothingAtAll {
                    announced = announced.saturating_add(1);
                }
            }
            assert_eq!(announced, round + 1, "round {round}");
        }
    }
}
