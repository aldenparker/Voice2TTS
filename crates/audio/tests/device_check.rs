//! Opening this machine's real microphone and speakers, by hand.
//!
//! Not part of `cargo test`. Every check here is `#[ignore]`d, because what it
//! measures is the machine rather than the code: whether *this* default output
//! starts its callback within a couple of hundred milliseconds is a fact about
//! a driver, and a suite that asserts it goes red when somebody switches to a
//! Bluetooth speaker. Unit tests test our code; this file is a way to look at
//! the hardware when a real fault is suspected.
//!
//! It exists because the answers are still worth having. "The app hears
//! nothing" has two very different causes — our ring never filled, or the
//! device never delivered — and this is how to tell them apart in a minute.
//!
//! ```text
//! cargo test -p voice2tts-audio --test device_check -- --ignored --nocapture
//! ```
//!
//! It plays nothing audible: the sink is opened at zero gain and fed silence.

// A measurement, not a library: `println!` IS its output, and a check that is
// pointed at a missing device should say so and stop.
#![expect(
    clippy::disallowed_macros,
    clippy::expect_used,
    reason = "a hand-run check whose whole output is stdout"
)]

use std::time::Duration;

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Chosen, Devices, Direction};
use voice2tts_audio::playback::Sink;
use voice2tts_core::pcm::Pcm;
use voice2tts_core::units::Gain;

/// What this machine has, by name, and which one it calls the default.
#[test]
#[ignore = "reports what is plugged into this machine; run it by hand"]
fn what_is_here() {
    for direction in [Direction::Input, Direction::Output] {
        match Devices::list(direction) {
            Ok(devices) => {
                println!("{direction} devices:");
                for one in devices.present() {
                    let mark = if one.is_default() { " (default)" } else { "" };
                    println!("  {}{mark}", one.name());
                }
                let chosen = devices.resolve(&Chosen::System).expect("a default");
                println!("  -> the system default resolves to {:?}", chosen.name());
            }
            Err(why) => println!("{direction} devices cannot be listed: {why}"),
        }
    }
}

/// Whether the default microphone actually delivers samples.
///
/// A muted microphone delivers silence, and silence is samples — so this
/// asserts that audio *arrived*, not that anything was loud.
#[test]
#[ignore = "opens the real default microphone; run it by hand"]
fn the_default_microphone_delivers() {
    let devices = Devices::list(Direction::Input).expect("a machine with a microphone");
    let device = devices.resolve(&Chosen::System).expect("a default input");
    println!("opening {:?}", device.name());
    let mut listening = Capture::open(device).expect("the default microphone opens");

    assert!(listening.stopped().is_none(), "it just opened");
    std::thread::sleep(Duration::from_millis(500));

    let heard = listening.take();
    println!(
        "  {} samples at {} Hz, {} dropped",
        heard.samples().len(),
        listening.rate().into_inner(),
        listening.dropped()
    );
    assert!(heard.is_finite(), "the driver produced NaNs");
    assert!(
        !heard.samples().is_empty(),
        "half a second passed and the microphone delivered nothing"
    );
    assert_eq!(
        listening.dropped(),
        0,
        "two seconds of ring, half a second of audio"
    );
}

/// Whether the default output actually asks for samples.
///
/// The one that used to live in `playback.rs` and failed intermittently on a
/// machine whose default output is a network speaker: a cold device can take
/// longer to start than any patience worth writing into a unit test. Here it
/// can afford to wait, and to say how long it waited.
#[test]
#[ignore = "opens the real default output; run it by hand"]
fn the_default_output_asks_for_samples() {
    let devices = Devices::list(Direction::Output).expect("a machine with an output");
    let device = devices.resolve(&Chosen::System).expect("a default output");
    println!("opening {:?}", device.name());
    // Silent on purpose: this runs on somebody's machine.
    let quiet = Gain::try_new(0.0).expect("muted is a legal gain");
    let mut sink = Sink::open(device, quiet).expect("the default output opens");

    assert!(sink.stopped().is_none(), "it just opened");
    let tenth = usize::try_from(sink.rate().into_inner()).unwrap_or(48_000) / 10;
    let silence = Pcm::new(vec![0.0; tenth], sink.rate());
    sink.play(&silence)
        .expect("a tenth of a second fits in four seconds");

    let mut waited = Duration::ZERO;
    let step = Duration::from_millis(50);
    while waited < Duration::from_secs(5) && sink.played() == 0 {
        std::thread::sleep(step);
        waited += step;
    }
    println!("  first callback after {} ms", waited.as_millis());
    assert!(
        sink.played() > 0,
        "five seconds and the device never asked for anything"
    );
}
