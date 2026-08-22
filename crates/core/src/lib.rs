//! What the app is, expressed as types. No I/O, no threads, no models.
//!
//! Everything in here is a pure function of its arguments, which is what makes
//! it testable on a machine that has downloaded nothing. That is not an
//! aesthetic preference: in 0.7 the equivalent module imported the translation
//! catalogue to work out a language route, so the tests for "which voice is
//! right for this output" quietly needed a model on disk â€” and four of them
//! passed here and failed in CI for exactly that reason.
//!
//! # What belongs here
//!
//! - the modes, as enums ([`modes`])
//! - settings, parsed once at the boundary
//! - the speech plan: what will be heard, what will be spoken, what is wrong
//! - text substitution rules
//!
//! # What does not
//!
//! Anything that reads a file, opens a device, loads a model or spawns a
//! thread. If a function here needs one of those, the design is wrong and the
//! shape to reach for is: take the answer as an argument.

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        reason = "a panic and its message ARE how a test reports failure. They \
                  stay warned-about in real code, where a panic is a crash \
                  somebody has to read a stack trace to explain."
    )
)]
// Principle 2: forbid, not deny. `core` is pure logic with no FFI and no hot
// loop, so there is no legitimate use of `unsafe` here -- now or later. `audio`
// keeps `deny`, so a real-time buffer can make a written exception if it ever
// genuinely needs one.
#![forbid(unsafe_code)]

pub mod advice;
pub mod cable;
pub mod endpoint;
pub mod hotkey;
pub mod language;
pub mod modes;
pub mod pcm;
pub mod plan;
pub mod runaway;
pub mod sentences;
pub mod settings;
pub mod silence;
pub mod streaming;
pub mod substitutions;
pub mod units;
pub mod version;
