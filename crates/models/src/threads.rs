//! How many threads the models get, and why not all of them.
//!
//! # The setting nobody set, and what it cost
//!
//! `CTranslate2` takes `num_threads_per_replica`, documented as "0 to use a
//! default value". The default value is **four**, on every machine, and `ct2rs`
//! passes zero. Nothing is wrong and nothing is reported; the app simply uses
//! four threads of however many the machine has.
//!
//! Measured in M5 on this machine — 32 hardware threads, `base.en`, int8, beam
//! 1, oneDNN, one pass over a buffer of the stated length:
//!
//! | threads | 2 s | 10 s | 30 s |
//! |---|---|---|---|
//! | 1 | 2373 ms | 2518 ms | 2887 ms |
//! | 2 | 1363 ms | 1797 ms | 2128 ms |
//! | 4 — the default nobody chose | 717 ms | 1041 ms | 1277 ms |
//! | 8 | 480 ms | 652 ms | 855 ms |
//! | 16 | 392 ms | 524 ms | 840 ms |
//! | 32 | 366 ms | 548 ms | 907 ms |
//!
//! Half again for a number, and then it stops: past sixteen the curve turns
//! back up, because the threads start queueing for memory rather than working.
//! A machine with sixty-four of them would be slower still.
//!
//! # Why the cap is not the core count
//!
//! Two reasons, and the second is the one that decided it.
//!
//! The recogniser is not the only thing running: the voice detector, synthesis,
//! playback and the interface are all on the same machine, and the person is
//! usually doing something else while they talk — that is what the app is
//! *for*. A recogniser holding every thread makes the window it lives in
//! stutter.
//!
//! And it would not even be faster. Thirty-two threads measured *worse* than
//! sixteen on the long buffers above. There is nothing to give up.
//!
//! `CAP` is therefore a ceiling on the *automatic* answer only. Somebody who
//! wants the whole machine says so, and gets it.

use std::num::NonZeroUsize;

use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::units::Threads;

/// The most threads [`Threads::Automatic`] will ever ask for.
///
/// Sixteen, from the table above: past it the curve turns back up. Not a limit
/// on what somebody can ask for — only on what the app decides unasked.
const CAP: usize = 16;

/// How many threads to run this model on.
///
/// The one place the machine is consulted. `core` may not look at it — that is
/// what keeps [`voice2tts_core::settings`] testable on a machine with any
/// number of cores — so the setting arrives as an intention and is turned into
/// a number here.
#[must_use]
pub fn resolve(threads: Threads) -> NonZeroUsize {
    match threads {
        Threads::Automatic => {
            // A machine that cannot say how parallel it is gets one thread
            // rather than a guess. Reported by [`unknown_parallelism`], which
            // the session assembler shows -- "we could not tell" is a
            // different situation from "this machine has one core", and this
            // function has nowhere to say so itself.
            let available = std::thread::available_parallelism().unwrap_or_else(|why| {
                tracing::warn!(%why, "this machine will not say how many threads it has");
                NonZeroUsize::MIN
            });
            let chosen = available.get().min(CAP);
            NonZeroUsize::new(chosen).unwrap_or(NonZeroUsize::MIN)
        }
        Threads::Exactly(count) => {
            let asked = usize::from(count.into_inner());
            NonZeroUsize::new(asked).unwrap_or(NonZeroUsize::MIN)
        }
    }
}

/// Advice when the machine will not say how parallel it is.
///
/// `None` on machines where the question answers, and always `None` when the
/// count was set by hand. This is the "reported" half of [`resolve`]'s
/// `Automatic` arm: `resolve` runs deep inside model loading with nowhere to
/// report to, so whoever assembles a session asks this and shows the answer.
#[must_use]
pub fn unknown_parallelism(threads: Threads) -> Option<Advice> {
    match threads {
        Threads::Exactly(_) => None,
        Threads::Automatic => std::thread::available_parallelism()
            .err()
            .map(|why| {
                Advice::note(
                    format!(
                        "This machine will not say how many processor threads it                          has ({why}), so recognition runs on one. Set the thread                          count by hand on the Advanced page if you know better."
                    ),
                    Where::Advanced,
                )
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::units::ThreadCount;

    /// Never test against what this machine happens to have. The property is
    /// that the automatic answer is legal and bounded, not that it equals a
    /// number the machine running the tests would produce.
    #[test]
    fn the_automatic_answer_is_at_least_one_and_never_runs_away() {
        let chosen = resolve(Threads::Automatic).get();
        assert!(chosen >= 1, "a model cannot run on no threads");
        assert!(
            chosen <= CAP,
            "{chosen} is past the cap the app sets itself"
        );
    }

    /// A number somebody asked for is a number they get, cap or no cap. The cap
    /// exists to keep the *automatic* answer polite, not to overrule anyone.
    #[test]
    fn asking_for_more_than_the_cap_is_honoured() {
        let asked = ThreadCount::try_new(64).expect("sixty-four is in range");
        assert_eq!(resolve(Threads::Exactly(asked)).get(), 64);
    }

    #[test]
    fn asking_for_one_gives_one() {
        let asked = ThreadCount::try_new(1).expect("one is in range");
        assert_eq!(resolve(Threads::Exactly(asked)).get(), 1);
    }

    /// A hand-set count never earns advice, and a machine that answers the
    /// parallelism question does not either. (The error path cannot be forced
    /// from a test; what CAN be pinned is that the advice never fires when
    /// nothing is wrong.)
    #[test]
    fn advice_only_when_the_machine_will_not_say() {
        let asked = voice2tts_core::units::ThreadCount::try_new(4).expect("legal");
        assert!(unknown_parallelism(Threads::Exactly(asked)).is_none());
        if std::thread::available_parallelism().is_ok() {
            assert!(unknown_parallelism(Threads::Automatic).is_none());
        }
    }
}
