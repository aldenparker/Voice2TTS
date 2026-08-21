//! Running the cable test by hand, against real devices.
//!
//! Not a test of behaviour — nothing here asserts. It is how the loopback
//! check is *verified* on a machine that has a cable, because a negative
//! answer from [`voice2tts_audio::loopback::prove`] is indistinguishable, from
//! inside the app, from a measurement that never worked.
//!
//! ```text
//! V2T_OUT="CABLE Input (VB-Audio Virtual Cable)" \
//! V2T_IN="CABLE Output (VB-Audio Virtual Cable)" \
//! cargo test -p voice2tts-audio --test loopback_check -- --ignored --nocapture
//! ```
//!
//! With neither set it lists what is here and tries every cable it recognises,
//! which is the useful thing to run first.

// A measurement, not a library: `println!` IS its output, and `expect` is how
// it reports that the device it was pointed at is not there.
#![expect(
    clippy::disallowed_macros,
    clippy::expect_used,
    reason = "a hand-run check whose whole output is stdout"
)]

use voice2tts_audio::devices::{Devices, Direction};
use voice2tts_audio::loopback;
use voice2tts_core::cable;

#[test]
#[ignore = "opens real devices and makes a noise; run it by hand"]
fn a_cable_carries_a_tone() {
    let outputs = Devices::list(Direction::Output).expect("a machine with sound");
    let inputs = Devices::list(Direction::Input).expect("a machine with sound");
    let out_names: Vec<String> = outputs
        .present()
        .iter()
        .map(|one| one.name().to_owned())
        .collect();
    let in_names: Vec<String> = inputs
        .present()
        .iter()
        .map(|one| one.name().to_owned())
        .collect();

    if let (Ok(speak_into), Ok(listen_on)) =
        (std::env::var("V2T_OUT"), std::env::var("V2T_IN"))
    {
        println!("\n{speak_into}\n  -> {listen_on}");
        println!(
            "  {}",
            loopback::prove_named(&speak_into, &listen_on).describe()
        );
        return;
    }

    println!("\noutputs:");
    for name in &out_names {
        println!("  {name}");
    }
    println!("inputs:");
    for name in &in_names {
        println!("  {name}");
    }

    let found = cable::cables(&out_names, &in_names);
    println!("\n{} cable(s) recognised", found.len());
    for one in &found {
        println!("\n{}", one.describe());
        let Some(heard_on) = one.heard_on() else {
            continue;
        };
        let proof = loopback::prove_named(one.speak_into(), heard_on);
        println!("  {}", proof.describe());
    }
    println!();
}

/// What a recording device is actually producing, if anything.
///
/// The other half of the diagnosis. A silent loopback means either the cable
/// is not routing or the recording never worked, and those two need different
/// people to fix them — so there has to be a way to tell.
#[test]
#[ignore = "opens a real device; run it by hand"]
fn what_a_device_hears() {
    let wanted = std::env::var("V2T_IN").expect("set V2T_IN to a recording device");
    let inputs = Devices::list(Direction::Input).expect("a machine with sound");
    let found = inputs
        .present()
        .iter()
        .find(|one| one.name() == wanted)
        .expect("a device by that name");

    let mut ears = voice2tts_audio::capture::Capture::open(found).expect("it opens");
    let mut heard: Vec<f32> = Vec::new();
    let until = std::time::Instant::now();
    while until.elapsed() < std::time::Duration::from_millis(1500) {
        heard.extend_from_slice(ears.take().samples());
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let peak = heard
        .iter()
        .fold(0.0_f32, |worst, one| worst.max(one.abs()));
    println!(
        "\n{wanted}\n  {} samples at {} Hz, peak {peak:.4}\n",
        heard.len(),
        ears.rate()
    );
}
