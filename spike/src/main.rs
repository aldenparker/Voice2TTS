//! M0 -- prove every load-bearing dependency builds and runs, on both platforms.
//!
//! Throwaway. Its output is the deliverable, not its code.
//!
//! Run it with what you have:
//!
//! ```text
//! cargo run                                  # no C++ toolchain needed
//! cargo run --features piper                 # + CMake, libclang
//! cargo run --features ct2                   # + CMake
//! cargo run --features cuda                  # + CUDA toolkit
//! ```
//!
//! A check that cannot find its model reports SKIP, not FAIL: a missing file is
//! a setup problem and a broken dependency is a planning problem, and telling
//! them apart is the entire point of running this.

mod audio;
mod japanese;
mod paths;
mod vad;

#[cfg(feature = "ct2")]
mod ct2;
#[cfg(feature = "piper")]
mod piper;

use std::time::Instant;

/// What one check concluded.
pub enum Outcome {
    /// It worked, and here is the evidence.
    Pass(String),
    /// It could not run, and this is what was missing. Not a failure.
    Skip(String),
    /// It ran and did not work. This is what M0 exists to surface.
    Fail(String),
}

pub type Check = fn() -> Outcome;

fn main() {
    println!("M0 -- foundations spike");
    println!("{}", "=".repeat(72));
    paths::report();
    println!();

    let checks: Vec<(&str, &str, Check)> = vec![
        ("audio", "cpal opens capture and playback", audio::check),
        ("japanese", "jpreprocess phonemises, dictionary compiled in", japanese::check),
        ("vad", "ort runs Silero and returns probabilities", vad::check),
        #[cfg(feature = "piper")]
        ("piper", "piper-rs synthesises through a voice", piper::check),
        #[cfg(feature = "ct2")]
        ("whisper", "ct2rs transcribes a WAV", ct2::whisper),
        #[cfg(feature = "ct2")]
        ("translate", "ct2rs translates through a Marian pair", ct2::translate),
        #[cfg(feature = "cuda")]
        ("cuda", "the same binary with and without CUDA present", ct2::cuda),
    ];

    let mut failed = 0_u32;
    let mut skipped = 0_u32;

    for (name, what, run) in checks {
        print!("  {name:<10} ");
        let started = Instant::now();
        let outcome = run();
        let took = started.elapsed();
        match outcome {
            Outcome::Pass(detail) => {
                println!("PASS  {what}\n             {detail}  [{:.2}s]", took.as_secs_f32());
            }
            Outcome::Skip(why) => {
                skipped += 1;
                println!("SKIP  {what}\n             {why}");
            }
            Outcome::Fail(why) => {
                failed += 1;
                println!("FAIL  {what}\n             {why}  [{:.2}s]", took.as_secs_f32());
            }
        }
    }

    println!("\n{}", "=".repeat(72));
    if failed > 0 {
        println!("{failed} failed, {skipped} skipped. A FAIL is a planning problem.");
        std::process::exit(1);
    }
    if skipped > 0 {
        println!("nothing failed, {skipped} skipped. A SKIP is a setup problem.");
        return;
    }
    println!("everything this build could check, passed.");
}
