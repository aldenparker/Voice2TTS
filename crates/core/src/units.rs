//! Numbers that carry their own rules.
//!
//! # The ladder
//!
//! Tenet 3 says that if something can be a type, it should be one. That is not
//! a single move — it is a ladder, and the rung matters. Reach for the highest
//! one the value actually supports:
//!
//! 1. **An enum**, when the set of values is closed and known. A trigger mode
//!    is three things and will never be a fourth without someone deciding so.
//!    See [`crate::modes`].
//!
//! 2. **A struct with real fields**, when the value is compound. A hotkey is
//!    not the string `"ctrl+alt+v"` — it is a set of modifiers and a key, and
//!    written that way there is nothing left to parse, mis-spell or compare
//!    case-insensitively at the wrong moment.
//!
//! 3. **A validated newtype**, when the value space is a genuinely open range.
//!    That is what this module is: a beam size is any number from 1 to 10, and
//!    no enum can say that usefully.
//!
//! 4. **A bare `String`**, only for text that has no shape: a substitution
//!    pattern somebody typed, a window title, the raw side of a file being
//!    parsed, something on its way to a screen.
//!
//! Rung 4 is where 0.7 sat for nearly everything, and it is where
//! `review_timeout_s = 0` came to mean "wait forever" in a setting whose
//! documentation promised the opposite.
//!
//! # Why these are generated
//!
//! `nutype` writes the constructor, and the constructor is the only way in —
//! private field, no literal, validation that cannot be skipped. The tests
//! below are green rather than red because there is no body left to write,
//! which is the whole argument for the dependency.

use nutype::nutype;

/// How many candidate transcriptions the recogniser carries at once.
///
/// One is a greedy search, not a beam. Beyond ten the extra candidates cost
/// time and change nothing — measured on this app's own utterances in 0.7.
#[nutype(
    validate(greater_or_equal = 1, less_or_equal = 10),
    derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        Eq,
        PartialOrd,
        Ord,
        Hash,
        Display,
        Default,
        Serialize,
        Deserialize,
        TryFrom
    ),
    default = 1
)]
pub struct BeamSize(u8);

/// How long the review window waits before giving up, in whole seconds.
///
/// The lower bound is the interesting one. 0.7 stored this as a bare float,
/// and a zero reached `threading.Event.wait(0)`, which means *no timeout* —
/// so a review dialog lost behind a game held the pipeline open forever, in
/// the one feature whose entire purpose is that nothing unreviewed is spoken.
/// A [`ReviewTimeout`] cannot be zero, so that bug has nowhere to live.
#[nutype(
    validate(greater_or_equal = 1, less_or_equal = 600),
    derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        Eq,
        PartialOrd,
        Ord,
        Hash,
        Display,
        Default,
        Serialize,
        Deserialize,
        TryFrom
    ),
    default = 30
)]
pub struct ReviewTimeout(u16);

/// A linear multiplier applied to one output device.
///
/// Finite is not pedantry: a NaN here propagates through the mixer and reaches
/// the sound card as silence, with nothing anywhere reporting a fault.
#[nutype(
    validate(finite, greater_or_equal = 0.0, less_or_equal = 4.0),
    derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        PartialOrd,
        Display,
        Default,
        Serialize,
        Deserialize,
        TryFrom
    ),
    default = 1.0
)]
pub struct Gain(f32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_beam_of_zero_is_not_a_search() {
        assert!(
            BeamSize::try_new(0).is_err(),
            "zero candidates is not a beam"
        );
        assert!(BeamSize::try_new(1).is_ok(), "one is greedy, but legal");
        assert!(
            BeamSize::try_new(11).is_err(),
            "past ten buys nothing measurable"
        );
    }

    /// The 0.7 bug, as a test. `review_timeout_s = 0` meant "wait forever".
    #[test]
    fn a_review_that_never_times_out_cannot_be_constructed() {
        assert!(
            ReviewTimeout::try_new(0).is_err(),
            "zero reached Event.wait(0), which is no timeout at all"
        );
        assert!(
            ReviewTimeout::try_new(1).is_ok(),
            "one second is legal, if brisk"
        );
    }

    #[test]
    fn a_gain_cannot_be_nan() {
        assert!(
            Gain::try_new(f32::NAN).is_err(),
            "NaN reaches the card as silence"
        );
        assert!(
            Gain::try_new(f32::INFINITY).is_err(),
            "nor can it be infinite"
        );
        assert!(Gain::try_new(0.0).is_ok(), "muted is a legitimate setting");
        assert!(Gain::try_new(4.0).is_ok(), "four is the documented ceiling");
        assert!(Gain::try_new(4.1).is_err(), "above it, the output clips");
    }

    /// The property that makes rung 3 worth the dependency: there is no way to
    /// hold one of these that has not been checked. No literal, no public
    /// field, no second constructor.
    #[test]
    fn the_only_way_in_is_through_the_check() {
        let beam = BeamSize::try_new(4).expect("four is in range");
        assert_eq!(beam.into_inner(), 4_u8);
    }
}
