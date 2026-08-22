//! Everything that arrives over the network, verified before it is trusted.
//!
//! Every download in the app runs through [`fetch`]: fetched over TLS,
//! checked against a digest, written whole or not at all. The modules above
//! it are the acquisition tables — what to get, from where, and what it must
//! hash to — for each thing the binary cannot carry:
//!
//! - [`runtime`] — ONNX Runtime, Microsoft's own release
//! - [`vad`] — the Silero voice activity model
//! - [`catalogue`] — converted Whisper recognition models
//! - [`library`] — Piper voices
//! - [`cuda`] — NVIDIA's runtime libraries, from NVIDIA's own wheel
//! - [`update`] — the app's own installer, never run, only fetched
//!
//! The one downloader *not* here is the translation-pair installer, which
//! lives beside the `Chain` that consumes it in `voice2tts-models` — it
//! still runs through [`fetch`], it just is not worth splitting a file over.
//!
//! # Why this is its own crate
//!
//! No native code of ours, deliberately: `models` carries the C++ risk, and
//! while the download half lived inside it, checking whether that half
//! builds on Linux meant building `CTranslate2`. Now
//! `cargo check -p voice2tts-fetch --target x86_64-unknown-linux-gnu` needs
//! only a C cross-compiler for the TLS stack — see this crate's
//! `Cargo.toml`.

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

pub mod catalogue;
pub mod cuda;
pub mod fetch;
pub mod library;
pub mod runtime;
pub mod update;
pub mod vad;
