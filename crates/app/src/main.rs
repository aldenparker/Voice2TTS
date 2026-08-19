//! The binary: wiring, logging, command line, single instance.
//!
//! Deliberately thin. Anything with a decision in it belongs in a library crate
//! where it can be tested without starting the application.

fn main() {
    println!(
        "Voice2TTS {} — nothing wired up yet.",
        env!("CARGO_PKG_VERSION")
    );
}
