//! Listening to a microphone.
//!
//! # The callback is not our thread
//!
//! `cpal` calls us from the operating system's audio thread, which will not
//! wait. Allocating, locking or logging in there produces a glitch in whatever
//! else that machine is playing, and on a bad day a dropout in a call.
//!
//! So the callback does exactly two things: mix to mono, and push samples into
//! a lock-free ring. Everything else — resampling, windowing, deciding whether
//! it was speech — happens on an ordinary thread reading the other end.
//!
//! # Overrun is counted, not swallowed
//!
//! If the reader falls behind, the ring fills and samples are lost. That is
//! survivable and it is *not* silent: the count comes back with the audio, so
//! a stage that is too slow shows up as "audio was dropped" rather than as
//! words going missing for no reason. 0.7's equivalent was
//! `except queue.Full: break`, with no log at all, and the app spoke a
//! truncated sentence.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cpal::traits::{DeviceTrait as _, StreamTrait as _};
use voice2tts_core::pcm::{Pcm, SampleRate};

use crate::devices::Present;
use crate::samples;

/// Whether a `cpal` error means the stream has stopped.
///
/// A glitch is not a dead device.
///
/// `cpal` reports a buffer over- or underrun through the same channel it
/// reports a disconnection. They are not the same thing: a glitch means the
/// operating system dropped a moment of audio while the machine was busy — a
/// 484 MB model loading on another thread will do it — and the stream keeps
/// running afterwards. A disconnection means the microphone is gone.
///
/// Treating the first as the second tears down and rebuilds a working stream
/// every time the machine is under load, which is when it can least afford it.
/// So a glitch is counted, and only the kinds that mean the device is actually
/// gone stop the stream.
///
/// The **recoverable** kinds are the ones listed, not the fatal ones, and that
/// is deliberate twice over. `cpal::ErrorKind` is `#[non_exhaustive]`, so a
/// `match` would need a `_` arm and this workspace forbids one — and a kind
/// added upstream that nobody here has thought about should stop the stream
/// and be reported, rather than be silently ignored.
pub(crate) const fn is_fatal(kind: cpal::ErrorKind) -> bool {
    !matches!(
        kind,
        // The operating system dropped a moment of audio. The stream lives.
        cpal::ErrorKind::Xrun
            // Another application has it for a moment.
            | cpal::ErrorKind::DeviceBusy
            // The default device changed and the stream followed it.
            | cpal::ErrorKind::DeviceChanged
            // Real-time scheduling was refused. Audio still plays.
            | cpal::ErrorKind::RealtimeDenied
    )
}

/// How much audio the ring holds.
///
/// Ten seconds. The reader is the listening thread, and in streaming mode it
/// is also the thread that runs the recogniser: a pass over the longest
/// buffer with the biggest model that streams at all takes two seconds on a
/// processor, and a ring that held two lost speech to exactly that. Ten is
/// enough for that and a machine that is busy besides, and the cost is under
/// two megabytes. A genuinely stuck reader is still noticed — [`Capture::dropped`]
/// counts what a full ring refuses, and the stages say so — rather than
/// found out from a missing word.
const RING_SECONDS: u32 = 10;

/// Why capture could not start, or has stopped.
#[derive(Debug, thiserror::Error)]
pub enum CaptureFault {
    /// The device would not say what it can do.
    #[error("{device} will not report a capture format: {why}")]
    NoFormat {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
    /// The device reports a rate outside anything usable.
    #[error("{device} reports a sample rate of {rate} Hz, which is not one")]
    ImpossibleRate {
        /// Which device.
        device: String,
        /// What it said.
        rate: u32,
    },
    /// The stream would not open.
    #[error("{device} will not open for capture: {why}")]
    WillNotOpen {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
    /// The device went away while it was open.
    ///
    /// The important one. 0.7 noticed this for input and not for output, so
    /// unplugging a headset mid-call left the app transcribing into nothing
    /// while reporting that it was speaking.
    #[error("{device} stopped: {why}")]
    Stopped {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
}

/// A microphone that is open, and the samples it has produced.
///
/// Dropping it closes the stream. That is the whole lifecycle: there is no
/// `stop()` that leaves a half-closed thing behind, and no way to read from one
/// that has been stopped.
#[non_exhaustive]
pub struct Capture {
    device: String,
    rate: SampleRate,
    from_device: rtrb::Consumer<f32>,
    dropped: Arc<AtomicU64>,
    glitches: Arc<AtomicU64>,
    failed: Arc<AtomicBool>,
    fault: Arc<std::sync::Mutex<Option<String>>>,
    /// Held to keep the stream alive; `cpal` stops on drop.
    _stream: cpal::Stream,
}

impl std::fmt::Debug for Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Capture")
            .field("device", &self.device)
            .field("rate", &self.rate)
            .field("dropped", &self.dropped.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Capture {
    /// Open a microphone at whatever rate it prefers.
    ///
    /// The device's own rate is used rather than 16 kHz being demanded: asking
    /// a device to resample is asking the driver to do it, and drivers vary in
    /// how well. [`crate::resample`] does it here, once, visibly.
    ///
    /// # Errors
    ///
    /// [`CaptureFault`] naming the device and which of the three ways it
    /// refused.
    pub fn open(device: &Present) -> Result<Self, CaptureFault> {
        let name = device.name().to_owned();
        let format = device.handle().default_input_config().map_err(|why| {
            CaptureFault::NoFormat {
                device: name.clone(),
                why: why.to_string(),
            }
        })?;

        let rate = SampleRate::try_new(format.sample_rate()).map_err(|_ignored| {
            CaptureFault::ImpossibleRate {
                device: name.clone(),
                rate: format.sample_rate(),
            }
        })?;
        let channels = usize::from(format.channels()).max(1);

        let capacity = usize::try_from(rate.into_inner().saturating_mul(RING_SECONDS))
            .unwrap_or(96_000);
        let (mut into_ring, from_device) = rtrb::RingBuffer::<f32>::new(capacity);

        let dropped = Arc::new(AtomicU64::new(0));
        let glitches = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let fault: Arc<std::sync::Mutex<Option<String>>> =
            Arc::new(std::sync::Mutex::new(None));

        let counting = Arc::clone(&dropped);
        let noticed = Arc::clone(&glitches);
        let broke = Arc::clone(&failed);
        let why_it_broke = Arc::clone(&fault);
        let told = name.clone();

        let config = cpal::StreamConfig {
            channels: format.channels(),
            sample_rate: format.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let stream = device
            .handle()
            .build_input_stream::<f32, _, _>(
                config,
                move |arrived: &[f32], _info: &cpal::InputCallbackInfo| {
                    // THE REAL-TIME PATH. No allocation, no locks, no logging.
                    // The mono mix is an average rather than a picked channel:
                    // picking is what 0.7 did, and a microphone wired to the
                    // other one produced perfect silence.
                    for frame in arrived.chunks(channels) {
                        if into_ring.push(samples::mean(frame)).is_err() {
                            // The reader is behind. Count it and carry on --
                            // stopping would turn a hiccup into a dead
                            // microphone, and counting is what makes it
                            // visible rather than mysterious.
                            counting.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                },
                move |why: cpal::Error| {
                    // Not the real-time path: `cpal` calls this from its own
                    // error thread. Still no logging, because it may not be.
                    if !is_fatal(why.kind()) {
                        noticed.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    if let Ok(mut held) = why_it_broke.lock() {
                        *held = Some(format!("{told}: {why}"));
                    }
                    broke.store(true, Ordering::Relaxed);
                },
                None,
            )
            .map_err(|why| CaptureFault::WillNotOpen {
                device: name.clone(),
                why: why.to_string(),
            })?;

        stream.play().map_err(|why| CaptureFault::WillNotOpen {
            device: name.clone(),
            why: why.to_string(),
        })?;

        tracing::info!(
            device = %name,
            rate = rate.into_inner(),
            channels,
            "listening"
        );
        Ok(Self {
            device: name,
            rate,
            from_device,
            dropped,
            glitches,
            failed,
            fault,
            _stream: stream,
        })
    }

    /// The device's name, for a report.
    #[must_use]
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The rate this device produces. Not the rate anything else wants.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// How many times the operating system reported a glitch.
    ///
    /// Not a dead device: a moment of audio the system dropped while the
    /// machine was busy. Worth showing, because a count that climbs is a
    /// machine that cannot keep up — and worth NOT treating as a
    /// disconnection, which would rebuild a working stream under load.
    #[must_use]
    pub fn glitches(&self) -> u64 {
        self.glitches.load(Ordering::Relaxed)
    }

    /// How many samples have been lost to a slow reader, in total.
    ///
    /// Nonzero means a stage downstream cannot keep up. It is worth showing:
    /// words going missing with no explanation is the failure this replaces.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Whether the device has gone away.
    ///
    /// A query with no side effects, safe to call in a loop. `Some` is the
    /// reason it stopped, which is what a user needs told.
    #[must_use]
    pub fn stopped(&self) -> Option<CaptureFault> {
        if !self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let why = self
            .fault
            .lock()
            .ok()
            .and_then(|held| held.clone())
            .unwrap_or_else(|| "the device stopped without saying why".to_owned());
        Some(CaptureFault::Stopped {
            device: self.device.clone(),
            why,
        })
    }

    /// Take whatever has been captured since the last call.
    ///
    /// Returns empty audio when nothing has arrived yet, which is the ordinary
    /// case between callbacks and not a problem. The caller loops.
    #[must_use]
    pub fn take(&mut self) -> Pcm {
        let waiting = self.from_device.slots();
        if waiting == 0 {
            return Pcm::empty(self.rate);
        }
        let mut got = Vec::with_capacity(waiting);
        for _ignored in 0..waiting {
            match self.from_device.pop() {
                Ok(sample) => got.push(sample),
                // The producer is the only writer and it never shrinks the
                // count, so this cannot happen -- but it is a `Result`, and
                // stopping early is the harmless reading of it.
                Err(_empty) => break,
            }
        }
        Pcm::new(got, self.rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every fault names the device. "the stream failed" with no name in it is
    /// the 0.7 report that took three exchanges to diagnose.
    #[test]
    fn every_fault_names_the_device() {
        let faults = [
            CaptureFault::NoFormat {
                device: "Microphone (USB)".to_owned(),
                why: "unsupported".to_owned(),
            },
            CaptureFault::ImpossibleRate {
                device: "Microphone (USB)".to_owned(),
                rate: 0,
            },
            CaptureFault::WillNotOpen {
                device: "Microphone (USB)".to_owned(),
                why: "in use".to_owned(),
            },
            CaptureFault::Stopped {
                device: "Microphone (USB)".to_owned(),
                why: "unplugged".to_owned(),
            },
        ];
        for fault in faults {
            assert!(fault.to_string().contains("Microphone (USB)"), "{fault}");
        }
    }

    /// This one opens the real default microphone if there is one. On a
    /// headless runner there is not, and that is a skip rather than a failure —
    /// which is the rule this codebase has about tests and hardware.
    #[test]
    fn a_real_microphone_produces_samples_or_is_absent() {
        use crate::devices::{Chosen, Devices, Direction};

        let Ok(devices) = Devices::list(Direction::Input) else {
            return; // no microphone here
        };
        let Ok(device) = devices.resolve(&Chosen::System) else {
            return;
        };
        let Ok(mut listening) = Capture::open(device) else {
            return; // present but not openable; `stopped` covers that at runtime
        };

        assert!(!listening.device().is_empty());
        assert!(listening.stopped().is_none(), "it just opened");

        // Give the callback a moment. Not an assertion about how much arrives:
        // a machine with a muted microphone produces silence, and silence is
        // samples.
        std::thread::sleep(std::time::Duration::from_millis(200));
        let heard = listening.take();
        assert_eq!(heard.rate(), listening.rate());
        assert!(heard.is_finite(), "the driver produced NaNs");
        assert_eq!(
            listening.dropped(),
            0,
            "two seconds of ring, 200 ms of audio"
        );
    }
}
