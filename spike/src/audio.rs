//! Does `cpal` see the devices and open a stream, on this platform?
//!
//! 0.7 used PortAudio through sounddevice. This is the substitution most likely
//! to be subtly worse rather than obviously broken, so the check reports what it
//! found rather than just that it found something.
//!
//! Note for the port: cpal 0.18 has a **native PipeWire backend**, which is the
//! Linux stack we intend to target. `name()` became `description()` in 0.18, and
//! `SampleRate` is now a plain `u32`.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::Outcome;

pub fn check() -> Outcome {
    let host = cpal::default_host();

    let inputs = match host.input_devices() {
        Ok(devices) => devices.count(),
        Err(e) => return Outcome::Fail(format!("cannot enumerate inputs: {e}")),
    };
    let outputs = match host.output_devices() {
        Ok(devices) => devices.count(),
        Err(e) => return Outcome::Fail(format!("cannot enumerate outputs: {e}")),
    };

    let Some(input) = host.default_input_device() else {
        return Outcome::Skip("no default input device on this machine".into());
    };
    let Some(output) = host.default_output_device() else {
        return Outcome::Skip("no default output device on this machine".into());
    };

    let in_config = match input.default_input_config() {
        Ok(c) => c,
        Err(e) => return Outcome::Fail(format!("no usable input config: {e}")),
    };
    let out_config = match output.default_output_config() {
        Ok(c) => c,
        Err(e) => return Outcome::Fail(format!("no usable output config: {e}")),
    };
    let in_rate = in_config.sample_rate();
    let out_rate = out_config.sample_rate();

    // Actually open both. Enumeration succeeding proves very little -- 0.7 had a
    // device that listed fine and then refused to open.
    let capture = input.build_input_stream(
        in_config.config(),
        move |_data: &[f32], _: &cpal::InputCallbackInfo| {},
        move |e| eprintln!("input stream error: {e}"),
        None,
    );
    let capture = match capture {
        Ok(s) => s,
        Err(e) => return Outcome::Fail(format!("cannot open capture: {e}")),
    };
    if let Err(e) = capture.play() {
        return Outcome::Fail(format!("capture opened but will not start: {e}"));
    }

    let playback = output.build_output_stream(
        out_config.config(),
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| data.fill(0.0),
        move |e| eprintln!("output stream error: {e}"),
        None,
    );
    let playback = match playback {
        Ok(s) => s,
        Err(e) => return Outcome::Fail(format!("cannot open playback: {e}")),
    };
    if let Err(e) = playback.play() {
        return Outcome::Fail(format!("playback opened but will not start: {e}"));
    }

    std::thread::sleep(std::time::Duration::from_millis(250));
    drop(capture);
    drop(playback);

    Outcome::Pass(format!(
        "host {:?}; {inputs} in / {outputs} out; capture {} @ {in_rate} Hz, playback {} @ {out_rate} Hz",
        host.id(),
        describe(&input),
        describe(&output),
    ))
}

fn describe(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_owned())
        .unwrap_or_else(|_| "<unnamed>".to_owned())
}
