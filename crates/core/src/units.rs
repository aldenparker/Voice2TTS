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

/// How many computation threads a model may use.
///
/// The lower bound is one, not zero, because zero threads is not a slower
/// setting — it is the spelling of "decide for me", and a number that means
/// something entirely different from the number next to it is the shape of
/// ambiguity this project exists to remove. A zero in a settings file becomes
/// [`Threads::Automatic`] before it ever reaches this type, which is the point:
/// there is no `ThreadCount` that means "no threads".
///
/// The upper bound is generous rather than principled: no machine gains from
/// more threads than this, and a settings file asking for a thousand is a
/// typo worth reporting.
#[nutype(
    validate(greater_or_equal = 1, less_or_equal = 256),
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
        Serialize,
        Deserialize,
        TryFrom
    )
)]
pub struct ThreadCount(u16);

/// How many threads to give the models, or who decides.
///
/// # Why this is not a number with a magic zero
///
/// `CTranslate2` takes `num_threads_per_replica`, where `0` means "choose a
/// default" — and the default it chooses is **four**, whatever the machine
/// has. Measured in M5 on `base.en`, a thirty-second buffer took 8219 ms at
/// four threads and 4084 ms at sixteen. Nothing was wrong; nothing was
/// reported; the app was simply using an eighth of the machine.
///
/// An enum rather than `Option<ThreadCount>` because both arms mean something
/// a reader has to know at the call site, and "None" does not say which.
/// [`Threads::Automatic`] is a decision the app makes and can explain, not an
/// absence.
///
/// Resolving it needs the machine, which `core` may not look at — see
/// `voice2tts_models::threads`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Threads {
    /// As many as this machine can usefully run.
    #[default]
    Automatic,
    /// Exactly this many, because somebody asked.
    Exactly(ThreadCount),
}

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

    /// Zero threads is `CTranslate2`'s spelling of "decide for me", and a
    /// number that means the opposite of the number beside it is exactly the
    /// ambiguity this module exists to remove.
    #[test]
    fn zero_threads_is_not_a_thread_count() {
        assert!(
            ThreadCount::try_new(0).is_err(),
            "zero means `choose for me` to CTranslate2, which is a different question"
        );
        assert!(ThreadCount::try_new(1).is_ok(), "one thread is legal");
        assert!(
            ThreadCount::try_new(1000).is_err(),
            "no machine has a thousand"
        );
    }

    /// Automatic is the default because most people never open the setting,
    /// and four threads on a sixteen-core machine is what happens when nobody
    /// decides.
    #[test]
    fn threads_default_to_letting_the_app_decide() {
        assert_eq!(Threads::default(), Threads::Automatic);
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
