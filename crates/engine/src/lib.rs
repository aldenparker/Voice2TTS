//! The stage graph: what runs on which thread, and what flows between them.
//!
//! # There is no pipeline object
//!
//! 0.7's `Pipeline` was 1,316 lines owning both engines, five threads, the
//! state machine, hotkeys, capture, the output sink, history and the review
//! hook. It was a god object because Python makes shared mutable state free,
//! and every one of its comments about who may touch what was a convention
//! rather than a rule.
//!
//! Here **each stage is a thread that exclusively owns its resource**, and the
//! channels between them are typed. Concretely, that buys three things:
//!
//! - No locks and no `assert self.stt is not None`. A stage cannot reach
//!   another stage's state, because it does not have it.
//! - The channel element type **is** the contract.
//!   [`voice2tts_core::language::Heard`] is not
//!   [`voice2tts_core::language::Spoken`], so the composer cannot hand the
//!   voice something in the wrong language.
//! - A stage is testable alone: give it an input channel and read the output.
//!
//! # The four stages, and why not five
//!
//! ```text
//! Listen ──Utterance──▶ Recognise ──Said──▶ Compose ──ToSpeak──▶ Speak
//! ```
//!
//! Synthesis and playback are one stage rather than two. The moment audio
//! exists it has to go to the device, so a channel between them would carry
//! every buffer exactly once with nothing ever waiting in it — a queue whose
//! depth is always zero is a function call with extra machinery. The *device*
//! already has a ring, in [`voice2tts_audio::playback`], where it belongs.
//!
//! # Backpressure is per link, and stated
//!
//! 0.7 had one bounded queue and one unbounded one, and the reasoning lived in
//! a comment. Every *data* link here is **bounded and blocking**, because each
//! one carries whole sentences somebody said and dropping one loses words. The
//! news link to the interface is the stated exception: deeper, and lossy by
//! design — a stage must never block on a window that stopped reading, so an
//! overflowing event is dropped and logged. See [`link`].
//!
//! The one place *audio* is dropped is the capture ring in
//! [`voice2tts_audio::capture`], where a late window is genuinely worse than no
//! window — and it is counted there rather than swallowed.

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        reason = "see voice2tts-core: a panic and its message ARE how a test \
                  reports failure, so the lints that forbid one are lifted \
                  inside test code and nowhere else."
    )
)]

pub mod assemble;
pub mod configuration;
pub mod downloads;
pub mod events;
pub mod firstrun;
pub mod link;
pub mod places;
pub mod session;
pub mod stages;

/// What the listening stage produces, re-exported so a caller wiring the graph
/// does not have to reach into `core` for one type.
pub use voice2tts_core::endpoint::Utterance;
