//! The binary: wiring, logging, command line, single instance.
//!
//! Deliberately thin. Anything with a decision in it belongs in a library crate
//! where it can be tested without starting the application.

fn main() {
    // `println!` is banned workspace-wide (PRINCIPLES.md 7): a windowed build
    // has no console, so a message written this way is not quiet, it is gone.
    // This placeholder is the one exception, and `expect` rather than `allow`
    // means the day tracing is wired up, this line starts warning until it goes.
    #[expect(
        clippy::disallowed_macros,
        reason = "placeholder before tracing exists; the expectation expires with it"
    )]
    {
        println!(
            "Voice2TTS {} — nothing wired up yet.",
            env!("CARGO_PKG_VERSION")
        );
    }
}
