//! Microphone capture, speaker playback, resampling and device enumeration.
//!
//! The one crate with a hard real-time constraint: the capture callback runs on
//! a thread the operating system will not wait for, so it must not allocate,
//! lock, or log. Everything it produces goes out through a lock-free queue and
//! is somebody else's problem.
//!
//! # What belongs here
//!
//! - opening and closing capture and playback streams (`cpal`)
//! - sample-rate conversion (`rubato`)
//! - enumerating devices, and matching a saved name to a present device
//! - noticing that a device has stopped and saying so
//!
//! # What does not
//!
//! Deciding what to do about any of it. A device that has gone away is a fact
//! this crate reports; whether that means "recover", "warn" or "stop" is the
//! engine's call.
//!
//! # Cross-platform note
//!
//! `cpal` covers WASAPI and ALSA/PipeWire, but *creating* a virtual microphone
//! does not belong here — it is a platform capability with genuinely different
//! answers (a driver the user installs on Windows, a `PipeWire` node the app can
//! make for itself on Linux) and it will live behind a platform trait.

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

pub mod capture;
pub mod devices;
pub mod echo;
pub mod loopback;
pub mod playback;
pub mod resample;
pub mod wav;

pub mod samples;
