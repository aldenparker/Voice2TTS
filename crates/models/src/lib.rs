//! Recognition, translation, synthesis and voice activity detection.
//!
//! Every model this app runs, behind an interface that says what it does rather
//! than which library does it. That boundary is not ceremony: `ct2rs` is the
//! single largest risk in the rewrite, and if it will not build somewhere, the
//! damage should be one crate wide. The *download* half of every model lives
//! in `voice2tts-fetch` — pure Rust, checkable anywhere — and this crate is
//! the half that needs the C++ to be worth having.
//!
//! # What belongs here
//!
//! - Whisper, through `CTranslate2`
//! - OPUS-MT translation chains, through the same
//! - Piper synthesis, through ONNX Runtime
//! - Silero voice activity detection, through the same
//! - Japanese phonemisation, compiled in rather than downloaded
//!
//! # What does not
//!
//! Which model to load. That follows from the settings and the plan, both of
//! which live in `core` — and `core` must never depend on this crate, so that
//! working out what the app intends to do stays testable on a machine with
//! nothing downloaded.
//!
//! # Proved, not present
//!
//! 0.7 shipped four checks that asked whether a file existed and called that
//! installed. A model handle in this crate should only be constructible by
//! actually loading the thing, so "checked it is there" and "proved it works"
//! cannot be confused — see `legacy/voice2tts/probe.py` for what that cost.

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        reason = "see voice2tts-core: a panic and its message ARE how a test
                  reports failure, so the lints that forbid one are lifted
                  inside test code and nowhere else."
    )
)]

pub mod cuda;
pub mod espeak;
pub mod phonemes;
pub mod recognise;
pub mod runtime;
pub mod synth;
pub mod threads;
pub mod translate;
pub mod vad;
pub mod voices;
pub mod whisper;
