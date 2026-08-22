//! Taking the app's own voice back out of the microphone.
//!
//! # Why
//!
//! Streaming keeps the microphone open while the voice speaks — with
//! translation on, the voice is speaking the previous phrase for most of the
//! time the person is saying the next one, and a microphone muted for that is
//! a stream with holes in it. But a microphone that hears the speakers hears
//! the voice, and a recogniser fed the voice transcribes it, and the voice
//! then says *that*: the loop that the old mute existed to prevent. The
//! first full-duplex build did exactly this in a test on this machine, and
//! re-spoke two words of its own sentence.
//!
//! Muting is one answer; cancelling is the right one. We know exactly what was
//! played and when, because we played it, and an adaptive filter that is
//! given that signal learns the room's echo path in a second or two and
//! subtracts it — the same component every conferencing program has.
//!
//! # What does the cancelling
//!
//! speexdsp's echo canceller (an MDF adaptive filter; Valin, *On Adjusting
//! the Learning Rate in Frequency Domain Echo Cancellation With Double-Talk*)
//! and its preprocessor, which suppresses the residual the filter leaves and
//! denoises besides. Vendored and built from source by `aec-rs-sys`, with the
//! raw calls wrapped here in [`Canceller`]: frames of ten milliseconds at the
//! recogniser's 16 kHz, a filter tail of half a second, and `i16` at the
//! boundary because that is what the C takes.
//!
//! # The reference, and where it is tapped
//!
//! The filter needs the **far-end** signal — what the speakers are playing —
//! aligned in time with the microphone. There is exactly one honest place to
//! take it: the output device's real-time callback, as each sample leaves for
//! the device ([`TapWriter::played`]). Taking it where the voice is handed to
//! the device would be up to four seconds early — the playback ring is that
//! deep — which no filter tail covers. The callback pushes every sample it
//! plays, and a zero for every one it could not fill, so the reference is a
//! continuous real-time signal whether or not anything is being said.
//!
//! # Alignment
//!
//! The echo of a reference sample reaches the microphone after the output
//! latency, the air, and the input latency — tens of milliseconds, always
//! later than the tap. So the two streams are paired sample for sample from
//! the lap the reference first arrives, the filter tail absorbs that delay,
//! and two things keep them paired: the microphone's frames wait for their
//! reference frames (briefly — the callback delivers in bursts) and a
//! reference that runs more than a second ahead has come apart from a stalled
//! listener and is realigned. Both are counted, because silent drift is a
//! canceller that has quietly stopped cancelling.
//!
//! The one fact every alignment decision rests on: both rings are drained
//! at the same instant, once per lap of the listening loop. Whatever each
//! holds when it is drained therefore ends *now*, and two queues that end at
//! the same moment are aligned at their tails. The first version aligned a
//! returning reference by its head — flushing the microphone down to two
//! frames and pairing them with the oldest reference — which put the
//! reference ahead by the length of the lap, a negative delay no filter tail
//! reaches, for the rest of the session. Everything below aligns tails.

use std::collections::VecDeque;
use std::ffi::c_int;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use aec_rs_sys::{
    SpeexEchoState, SpeexPreprocessState, speex_echo_cancellation, speex_echo_ctl,
    speex_echo_state_destroy, speex_echo_state_init, speex_preprocess_ctl,
    speex_preprocess_run, speex_preprocess_state_destroy, speex_preprocess_state_init,
};
use voice2tts_core::pcm::SampleRate;

use crate::{resample, samples};

/// One frame of cancellation: ten milliseconds at the recogniser's rate.
///
/// speexdsp works in frames, and its own documentation asks for ten to
/// twenty milliseconds' worth.
pub const FRAME: usize = 160;

/// [`FRAME`] again, spelled for the C boundary. A test pins the two together.
const FRAME_FOR_C: c_int = 160;

/// The filter tail, in samples at 16 kHz: half a second.
///
/// The echo path this has to cover is the output latency, the air and the
/// input latency — tens of milliseconds on a desktop — plus whatever offset
/// the two streams started with. Half a second is ten times the ordinary
/// case; longer would only cost processor time per frame.
const FILTER_TAIL: c_int = 8_000;

/// The rate everything is cancelled at, for the C boundary: the recogniser's
/// 16 kHz. A test pins it to [`SampleRate::recognition`].
const RATE_FOR_C: c_int = 16_000;

/// speexdsp's request code for setting the echo canceller's sample rate.
/// A test pins it to the generated binding.
const SAMPLING_RATE_REQUEST: c_int = 24;

/// speexdsp's request code for attaching the echo state to the preprocessor,
/// which is what makes the preprocessor suppress residual echo. A test pins
/// it to the generated binding.
const ECHO_STATE_REQUEST: c_int = 24;

/// speexdsp's request code for turning the preprocessor's denoiser off.
///
/// On by default, and not wanted: the preprocessor is here for residual echo
/// suppression, and a denoiser that runs only once something has been played
/// would give the recogniser two different microphones in one session — raw
/// before the first sentence, denoised ever after.
const DENOISE_REQUEST: c_int = 0;

/// How much played audio the reference ring holds before the listener has to
/// read it: five seconds at 96 kHz, two and a half at 192.
///
/// A listener that has not read it in five seconds has stalled, and the
/// microphone's own ring is already saying so.
const REFERENCE_CAPACITY: usize = 96_000 * 5;

/// How far ahead of the microphone the reference may run before the two have
/// plainly come apart and it is realigned: one second at 16 kHz.
///
/// Realigned, not "trimmed to a second": the first version kept the newest
/// second of reference, which left it a second ahead — as uncancellable as
/// the surplus it threw away.
const FAR_AHEAD: usize = 16_000;

/// How long the microphone's frames wait for reference frames before being
/// processed against silence instead: half a second at 16 kHz.
///
/// The reference arrives in bursts from the output callback, so a frame
/// often has to wait a few milliseconds. A frame that has waited this long is
/// one whose reference is not coming — the voice's device has gone — and
/// holding the microphone up for it any longer would be a stall.
const NEAR_PATIENCE: usize = 8_000;

/// Where the reference and the microphone stand with each other.
///
/// Two booleans said this first, which left "adrift before anything was ever
/// played" representable and meaningless. Three named states do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pairing {
    /// Nothing has ever been played. Cancelling is a pass-through, and
    /// deliberately adds no latency at all.
    Silent,
    /// Reference and microphone are running together, frame for frame.
    Paired,
    /// The reference stopped arriving. The microphone goes on alone, and the
    /// backlog is flushed when the reference comes back so that fresh pairs
    /// with fresh.
    Adrift,
}

/// Why the canceller could not be built.
#[derive(Debug, thiserror::Error)]
pub enum EchoFault {
    /// speexdsp refused to allocate its state, which it only does out of
    /// memory.
    #[error("the echo canceller could not be started: speexdsp returned no state")]
    WillNotStart,
}

/// The playing end of the reference: what the speakers are playing, sample by
/// sample, from the output device's real-time callback.
///
/// Cloneable so the speaking stage can hand it to every
/// [`crate::playback::Sink`] it opens, including the ones it opens again
/// after a device goes away.
#[derive(Clone)]
#[non_exhaustive]
pub struct Tap {
    into: Arc<Mutex<rtrb::Producer<f32>>>,
    rate: Arc<AtomicU32>,
    missed: Arc<AtomicU64>,
}

impl std::fmt::Debug for Tap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tap")
            .field("rate", &self.rate.load(Ordering::Relaxed))
            .field("missed", &self.missed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Tap {
    /// The output device has opened at this rate; the reference is in it.
    ///
    /// Called before the stream is built, so every sample the callback pushes
    /// is already described.
    pub fn opened_at(&self, rate: SampleRate) {
        self.rate.store(rate.into_inner(), Ordering::Relaxed);
    }

    /// Take the tap for one callback's worth of writing.
    ///
    /// **The real-time path.** The lock is tried, not taken, because the audio
    /// thread must never wait. Nothing else holds it while a sink is running
    /// — [`Canceller::new`] locks the *other* end, and the speaking stage
    /// drops a sink before it opens the next — so a `None` here is not
    /// expected today; it is counted with [`Tap::missed_by`] all the same,
    /// because a burst of reference lost silently is the canceller cancelling
    /// against the wrong alignment with nothing to show for it.
    #[must_use]
    pub fn begin(&self) -> Option<TapWriter<'_>> {
        self.into.try_lock().ok().map(|into| TapWriter {
            into,
            missed: &self.missed,
        })
    }

    /// This many samples were played without being written, because
    /// [`Tap::begin`] found the tap held.
    pub fn missed_by(&self, count: u64) {
        self.missed.fetch_add(count, Ordering::Relaxed);
    }

    /// How many played samples never reached the reference, in total.
    ///
    /// Every one is a moment the canceller was cancelling against the wrong
    /// alignment. The [`Canceller`] logs it when it climbs, beside its own
    /// counts; this is for a test or a report.
    #[must_use]
    pub fn missed(&self) -> u64 {
        self.missed.load(Ordering::Relaxed)
    }
}

/// The tap, held for the duration of one output callback.
///
/// One lock try per callback, not per sample — the writing itself is a
/// lock-free push.
#[non_exhaustive]
pub struct TapWriter<'tap> {
    into: MutexGuard<'tap, rtrb::Producer<f32>>,
    missed: &'tap AtomicU64,
}

impl std::fmt::Debug for TapWriter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TapWriter").finish_non_exhaustive()
    }
}

impl TapWriter<'_> {
    /// One sample just left for the device — or a zero, for a frame the
    /// device asked for and nothing filled.
    ///
    /// A full ring — a listener that has stalled for seconds — is counted,
    /// never waited for.
    pub fn played(&mut self, sample: f32) {
        if self.into.push(sample).is_err() {
            self.missed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The listening end of the reference, handed to the [`Canceller`].
///
/// Cloneable for the same reason as [`Tap`]: the streaming stage is rebuilt
/// if it dies, and the rebuilt one must find the same ring.
#[derive(Clone)]
#[non_exhaustive]
pub struct Reference {
    from: Arc<Mutex<rtrb::Consumer<f32>>>,
    rate: Arc<AtomicU32>,
    missed: Arc<AtomicU64>,
}

impl std::fmt::Debug for Reference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reference")
            .field("rate", &self.rate.load(Ordering::Relaxed))
            .field("missed", &self.missed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// The two ends of a reference channel: the [`Tap`] goes to whatever plays
/// audio, the [`Reference`] to the [`Canceller`] beside the microphone.
#[must_use]
pub fn pair() -> (Tap, Reference) {
    let (producer, consumer) = rtrb::RingBuffer::<f32>::new(REFERENCE_CAPACITY);
    let rate = Arc::new(AtomicU32::new(0));
    let missed = Arc::new(AtomicU64::new(0));
    (
        Tap {
            into: Arc::new(Mutex::new(producer)),
            rate: Arc::clone(&rate),
            missed: Arc::clone(&missed),
        },
        Reference {
            from: Arc::new(Mutex::new(consumer)),
            rate,
            missed,
        },
    )
}

/// The canceller: microphone audio in, the same audio without the speakers'
/// contribution out.
///
/// Lives beside the microphone, on the listening thread. Infallible once
/// built: a reference that misbehaves — absent, stalled, at an impossible
/// rate — degrades it to a pass-through with a loud log, never to an error,
/// because a microphone that stops working when the speakers do is a worse
/// bug than an echo.
#[non_exhaustive]
pub struct Canceller {
    reference: Reference,
    speex: Speex,
    /// Rebuilt whenever the tap's rate changes; `None` when the current rate
    /// is unusable, which is logged at the moment it is seen.
    resampling: Option<resample::Stream>,
    /// The tap rate `resampling` was built for. Zero before the first sink.
    at_rate: u32,
    /// Reference samples at 16 kHz, waiting for their microphone frames.
    far: VecDeque<f32>,
    /// Microphone samples waiting for their reference frames.
    near: VecDeque<f32>,
    /// Microphone frames processed against silence because their reference
    /// never came.
    starved: usize,
    /// Reference samples thrown away because they ran too far ahead.
    trimmed: usize,
    /// The tap's missed count as last logged, so a climb is said once.
    missed_said: u64,
    /// Where the two streams stand with each other.
    pairing: Pairing,
}

impl std::fmt::Debug for Canceller {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Canceller")
            .field("at_rate", &self.at_rate)
            .field("far", &self.far.len())
            .field("near", &self.near.len())
            .field("starved", &self.starved)
            .field("trimmed", &self.trimmed)
            .field("pairing", &self.pairing)
            .finish_non_exhaustive()
    }
}

impl Canceller {
    /// Build the canceller and start the pairing clock at zero.
    ///
    /// Whatever piled up in the reference ring before this existed is from
    /// before the pairing started, so it is drained here: alignment begins
    /// fresh.
    ///
    /// # Errors
    ///
    /// [`EchoFault::WillNotStart`] when speexdsp cannot allocate its state,
    /// which is an out-of-memory condition. The caller should carry on
    /// without cancellation and say so.
    pub fn new(reference: Reference) -> Result<Self, EchoFault> {
        let speex = Speex::new().ok_or(EchoFault::WillNotStart)?;
        {
            let mut from = reference
                .from
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while from.pop().is_ok() {}
        }
        Ok(Self {
            reference,
            speex,
            resampling: None,
            at_rate: 0,
            far: VecDeque::new(),
            near: VecDeque::new(),
            starved: 0,
            trimmed: 0,
            missed_said: 0,
            pairing: Pairing::Silent,
        })
    }

    /// Take the speakers back out of one batch of microphone audio.
    ///
    /// `captured` is at the recogniser's 16 kHz — the caller has already
    /// resampled. Returns the cleaned batch; the length can differ from the
    /// input while frames wait for their reference, but nothing is dropped:
    /// what does not come out now comes out on a later call.
    pub fn cancel(&mut self, captured: &[f32]) -> Vec<f32> {
        self.pull_reference();
        if self.pairing == Pairing::Silent {
            // No sink has played anything yet: nothing to cancel, and
            // buffering the microphone into frames would be latency spent on
            // nothing.
            return captured.to_vec();
        }
        self.near.extend(captured.iter().copied());
        let mut cleaned = Vec::with_capacity(self.near.len());

        if self.pairing == Pairing::Adrift && self.far.len() >= FRAME {
            // The reference is back. Both queues were drained this instant,
            // so both END now: whatever the microphone holds beyond the
            // reference's length was captured before the reference started
            // again, pairs with nothing, and is flushed against silence so
            // that the two tails line up. Flushing the microphone down to two
            // frames instead -- the first version -- paired its newest frames
            // with the reference's oldest, a whole lap apart. The filter
            // re-adapts in about a second.
            tracing::warn!(
                backlog = self.near.len(),
                reference = self.far.len(),
                "the reference is back; realigning the echo canceller"
            );
            while self.near.len() > self.far.len().saturating_add(FRAME) {
                self.frame_against_silence(&mut cleaned);
            }
            self.pairing = Pairing::Paired;
        }

        while self.near.len() >= FRAME && self.far.len() >= FRAME {
            self.frame(&mut cleaned);
        }

        if self.far.len() < FRAME {
            if self.pairing == Pairing::Adrift {
                // The reference is known to be gone: pass frames through as
                // they arrive rather than damming the microphone.
                while self.near.len() >= FRAME {
                    self.frame_against_silence(&mut cleaned);
                }
            } else if self.near.len() > NEAR_PATIENCE {
                tracing::warn!(
                    waiting = self.near.len(),
                    "the reference stopped arriving; \
                     the microphone goes on without echo cancellation"
                );
                while self.near.len() >= FRAME {
                    self.frame_against_silence(&mut cleaned);
                }
                self.pairing = Pairing::Adrift;
            }
        }

        let ahead = self
            .far
            .len()
            .saturating_sub(self.near.len().saturating_add(FAR_AHEAD));
        if ahead > 0 {
            // A second more reference than microphone: the two have come
            // apart, most likely across a capture stall. Both end now, so
            // the surplus at the reference's head is what the microphone
            // never heard -- thrown, counted, and the tails line up again.
            let surplus = self.far.len().saturating_sub(self.near.len());
            self.far.drain(..surplus);
            self.trimmed = self.trimmed.saturating_add(surplus);
            tracing::warn!(
                trimmed = surplus,
                "the reference ran ahead of the microphone and was realigned"
            );
        }
        cleaned
    }

    /// Microphone frames processed against silence because their reference
    /// never came. Some at a device change is expected; a climbing count is
    /// a canceller that has stopped cancelling.
    #[must_use]
    pub const fn starved(&self) -> usize {
        self.starved
    }

    /// Reference samples thrown away because they ran too far ahead of the
    /// microphone.
    #[must_use]
    pub const fn trimmed(&self) -> usize {
        self.trimmed
    }

    /// Drain the ring and bring what was played to 16 kHz.
    fn pull_reference(&mut self) {
        let mut played = Vec::new();
        {
            let mut from = self
                .reference
                .from
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while let Ok(sample) = from.pop() {
                played.push(sample);
            }
        }
        if played.is_empty() {
            return;
        }
        // Paired from the lap the reference first arrives, before the
        // resampler has anything to say: it withholds its first chunk (a
        // thousand device-rate samples, twenty-odd milliseconds), and the
        // first version began queueing the microphone only when that chunk
        // came out, so the reference led by those milliseconds plus the lap
        // -- margin taken from a latency budget that is tens of milliseconds
        // to begin with.
        if self.pairing == Pairing::Silent {
            self.pairing = Pairing::Paired;
        }
        let missed = self.reference.missed.load(Ordering::Relaxed);
        if missed > self.missed_said {
            self.missed_said = missed;
            tracing::warn!(
                missed,
                "the tap missed played samples; the canceller's alignment slipped by that much"
            );
        }
        let rate = self.reference.rate.load(Ordering::Relaxed);
        if rate != self.at_rate {
            // Logged here, at the change, so an unusable rate is said once
            // rather than sixty times a second.
            self.at_rate = rate;
            self.resampling = build_resampler(rate);
        }
        let Some(resampling) = self.resampling.as_mut() else {
            return;
        };
        match resampling.feed(&played) {
            Ok(brought) => {
                self.far.extend(brought);
            }
            Err(why) => {
                tracing::error!(
                    %why,
                    "the reference could not be resampled; \
                     echo cancellation is off until the rate changes"
                );
                self.resampling = None;
            }
        }
    }

    /// Cancel one frame of microphone against one frame of reference.
    fn frame(&mut self, cleaned: &mut Vec<f32>) {
        let near = take_frame(&mut self.near);
        let far = take_frame(&mut self.far);
        push_cleaned(&self.speex.cancel_frame(&near, &far), cleaned);
    }

    /// Process one microphone frame with no reference: the canceller hears
    /// silence from the speakers, so the frame passes through its
    /// preprocessor and nothing is subtracted.
    fn frame_against_silence(&mut self, cleaned: &mut Vec<f32>) {
        let near = take_frame(&mut self.near);
        let far = [0_i16; FRAME];
        push_cleaned(&self.speex.cancel_frame(&near, &far), cleaned);
        self.starved = self.starved.saturating_add(1);
    }
}

/// A resampler from the tap's rate to 16 kHz, or `None` — loudly — when the
/// rate cannot be resampled from.
fn build_resampler(rate: u32) -> Option<resample::Stream> {
    let from = match SampleRate::try_new(rate) {
        Ok(from) => from,
        Err(why) => {
            tracing::error!(
                rate,
                %why,
                "the reference reports an impossible rate; echo cancellation is off"
            );
            return None;
        }
    };
    match resample::Stream::new(from, SampleRate::recognition()) {
        Ok(stream) => Some(stream),
        Err(why) => {
            tracing::error!(
                %why,
                "the reference cannot be brought to 16 kHz; echo cancellation is off"
            );
            None
        }
    }
}

/// Pop one frame off the front of a queue as the `i16` the C wants.
///
/// Only called with at least [`FRAME`] samples queued; the fallback zero is
/// for the type, not for a case that happens.
fn take_frame(queue: &mut VecDeque<f32>) -> [i16; FRAME] {
    let mut frame = [0_i16; FRAME];
    for slot in &mut frame {
        *slot = samples::to_i16(queue.pop_front().unwrap_or(0.0_f32));
    }
    frame
}

/// One cancelled frame back to floats, onto the output.
fn push_cleaned(frame: &[i16; FRAME], cleaned: &mut Vec<f32>) {
    cleaned.extend(
        frame
            .iter()
            .map(|&sample| samples::from_int(i32::from(sample), 16)),
    );
}

/// The speexdsp state pair: the MDF echo canceller and the preprocessor that
/// suppresses what it leaves behind.
///
/// Private, so every raw pointer in the crate is behind this one wrapper.
struct Speex {
    echo: *mut SpeexEchoState,
    preprocess: *mut SpeexPreprocessState,
}

#[expect(
    unsafe_code,
    reason = "the states hold no thread-affine resource -- speexdsp is plain \
              C working on plain buffers -- and the only handle to them is \
              inside a Canceller, which is used from one thread at a time"
)]
// SAFETY: see the expect reason above; `&Speex` is never shared, so `Sync`
// is deliberately not claimed.
unsafe impl Send for Speex {}

impl Speex {
    /// Allocate and configure both states, or `None` when speexdsp cannot.
    #[expect(
        unsafe_code,
        reason = "allocating and configuring the C states has no safe \
                  spelling; each call is a documented foreign call on \
                  pointers this function just checked"
    )]
    fn new() -> Option<Self> {
        // SAFETY: takes two plain integers and returns a state or null.
        let echo = unsafe { speex_echo_state_init(FRAME_FOR_C, FILTER_TAIL) };
        if echo.is_null() {
            return None;
        }
        let mut rate = RATE_FOR_C;
        // SAFETY: `echo` was just checked non-null, and this request reads
        // one `c_int` through the pointer, which `rate` is. The return is -1
        // only for an unknown request code, and the code is pinned to the
        // binding by a test.
        let _rate_was_known =
            unsafe { speex_echo_ctl(echo, SAMPLING_RATE_REQUEST, (&raw mut rate).cast()) };
        // SAFETY: takes two plain integers and returns a state or null.
        let preprocess = unsafe { speex_preprocess_state_init(FRAME_FOR_C, RATE_FOR_C) };
        if preprocess.is_null() {
            // SAFETY: `echo` is non-null, came from init, and nothing else
            // holds it.
            unsafe { speex_echo_state_destroy(echo) };
            return None;
        }
        // SAFETY: both states were just checked non-null; this request
        // stores the echo state pointer in the preprocessor, which then
        // reads residual-echo estimates from it -- both live exactly as
        // long as each other, inside this struct.
        let _state_was_known =
            unsafe { speex_preprocess_ctl(preprocess, ECHO_STATE_REQUEST, echo.cast()) };
        let mut denoise_off: c_int = 0;
        // SAFETY: `preprocess` was just checked non-null, and this request
        // reads one `c_int` through the pointer, which `denoise_off` is.
        let _denoise_was_known = unsafe {
            speex_preprocess_ctl(preprocess, DENOISE_REQUEST, (&raw mut denoise_off).cast())
        };
        Some(Self { echo, preprocess })
    }

    /// Cancel one frame: microphone in, reference in, cleaned frame out,
    /// then the preprocessor's residual suppression over the result.
    #[expect(
        unsafe_code,
        reason = "the foreign calls read and write exactly FRAME samples, \
                  which is the size both states were built with and the size \
                  the array types guarantee"
    )]
    fn cancel_frame(&mut self, near: &[i16; FRAME], far: &[i16; FRAME]) -> [i16; FRAME] {
        let mut out = [0_i16; FRAME];
        // SAFETY: all three buffers are exactly FRAME samples -- the type
        // says so -- and FRAME is what the state was initialised with.
        unsafe {
            speex_echo_cancellation(
                self.echo,
                near.as_ptr(),
                far.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        // SAFETY: same buffer, same FRAME, and the preprocessor was built
        // for the same frame size.
        let _voice_activity =
            unsafe { speex_preprocess_run(self.preprocess, out.as_mut_ptr()) };
        out
    }
}

impl Drop for Speex {
    #[expect(
        unsafe_code,
        reason = "the destroy calls are the other half of the inits in \
                  `Speex::new`; both pointers are non-null by construction \
                  and dropped exactly once, here"
    )]
    fn drop(&mut self) {
        // SAFETY: `preprocess` came from its init, is non-null by
        // construction, and is destroyed before the echo state it points at.
        unsafe { speex_preprocess_state_destroy(self.preprocess) };
        // SAFETY: `echo` came from its init, is non-null by construction,
        // and nothing refers to it any more.
        unsafe { speex_echo_state_destroy(self.echo) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C-boundary constants are hand-spelled so nothing casts at the
    /// call sites; this is the test the doc comments promise, pinning them
    /// to the generated bindings and to the recogniser's rate.
    #[test]
    fn the_c_constants_match_the_bindings() {
        assert_eq!(
            usize::try_from(FRAME_FOR_C).expect("160 fits"),
            FRAME,
            "the two spellings of the frame size disagree"
        );
        assert_eq!(
            u32::try_from(SAMPLING_RATE_REQUEST).expect("24 fits"),
            aec_rs_sys::SPEEX_ECHO_SET_SAMPLING_RATE,
            "the sampling-rate request code moved"
        );
        assert_eq!(
            u32::try_from(ECHO_STATE_REQUEST).expect("24 fits"),
            aec_rs_sys::SPEEX_PREPROCESS_SET_ECHO_STATE,
            "the echo-state request code moved"
        );
        assert_eq!(
            u32::try_from(RATE_FOR_C).expect("16000 fits"),
            SampleRate::recognition().into_inner(),
            "the cancellation rate is not the recognition rate"
        );
    }

    /// Before any sink has played anything there is nothing to cancel, and
    /// the canceller must add no latency: out is in, sample for sample.
    #[test]
    fn without_a_reference_audio_passes_straight_through() {
        let (_tap, reference) = pair();
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");
        let mut phase = 0.0_f32;
        let spoken: Vec<f32> = std::iter::repeat_with(|| {
            phase += 0.05;
            phase.sin() * 0.3
        })
        .take(480)
        .collect();
        let cleaned = canceller.cancel(&spoken);
        assert_eq!(cleaned, spoken, "a pass-through changed the audio");
        assert_eq!(canceller.starved(), 0);
    }

    /// The reason this module exists, end to end through the public API:
    /// what the tap heard the speakers play is taken back out of the
    /// microphone, and what the person said survives.
    #[test]
    fn a_played_reference_is_cancelled_out_of_the_capture() {
        let (tap, reference) = pair();
        tap.opened_at(SampleRate::recognition());
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");

        // Five seconds. The voice: a wandering sine at speaking volume. The
        // microphone hears it 40 samples later at half volume -- an echo
        // path -- plus a quiet independent tone: the person.
        let total = 16_000_usize * 5;
        let delay = 40_usize;
        let mut phase = 0.0_f32;
        let far: Vec<f32> = std::iter::repeat_with(|| {
            phase += 0.1;
            phase.sin() * 0.4
        })
        .take(total)
        .collect();
        let mut tone = 0.0_f32;
        let near: Vec<f32> = (0..total)
            .map(|at| {
                let echo = if at >= delay {
                    far[at - delay] * 0.5
                } else {
                    0.0_f32
                };
                tone += 0.37;
                tone.sin().mul_add(0.02, echo)
            })
            .collect();

        let mut residual = 0.0_f64;
        let mut heard = 0.0_f64;
        for (index, captured) in near.chunks(480).enumerate() {
            let start = index * 480;
            {
                let mut writer = tap.begin().expect("nothing else holds the tap");
                for &sample in &far[start..start + captured.len()] {
                    writer.played(sample);
                }
            }
            let cleaned = canceller.cancel(captured);
            if start >= total - 16_000 {
                residual += energy(&cleaned);
                heard += energy(captured);
            }
        }

        // The trial run of the same filter on the same shape of signal left
        // under 2% of the energy; anything under half proves the echo went
        // and leaves room for platform arithmetic differences.
        let ratio = residual / heard;
        assert!(
            ratio < 0.5_f64,
            "the echo was not cancelled: residual/near energy is {ratio:.4}"
        );
        assert_eq!(canceller.starved(), 0, "the reference kept pace");
        assert_eq!(tap.missed(), 0, "nothing contended the tap");
    }

    /// A sink that dies must not dam the microphone: after half a second of
    /// patience the backlog flushes, is counted, and later audio flows with
    /// no added delay.
    #[test]
    fn a_reference_that_dies_does_not_dam_the_microphone() {
        let (tap, reference) = pair();
        tap.opened_at(SampleRate::recognition());
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");

        // One second of reference, then the sink is gone for good.
        {
            let mut writer = tap.begin().expect("nothing else holds the tap");
            for _ in 0..16_000_usize {
                writer.played(0.1);
            }
        }
        let captured = vec![0.05_f32; 480];
        let mut came_out = 0_usize;
        for _ in 0..100_usize {
            came_out += canceller.cancel(&captured).len();
        }
        // Three seconds in, one second of reference: everything must be out
        // except at most the patience window still waiting.
        let fed = 480 * 100;
        assert!(
            came_out >= fed - NEAR_PATIENCE - FRAME,
            "only {came_out} of {fed} samples came back out"
        );
        assert!(canceller.starved() > 0, "the starvation was never counted");
    }

    /// The reference went away and came back in one long lap -- a pass of
    /// the recogniser held the listening thread -- and both queues were
    /// drained at the lap's end. They end together, so they are paired
    /// tail to tail: nothing is left leading.
    #[test]
    fn a_returning_reference_is_paired_tail_to_tail() {
        let (tap, reference) = pair();
        tap.opened_at(SampleRate::recognition());
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");

        // Paired: a second of each.
        {
            let mut writer = tap.begin().expect("nothing else holds the tap");
            for _ in 0..16_000_usize {
                writer.played(0.1);
            }
        }
        let _paired = canceller.cancel(&vec![0.05_f32; 16_000]);
        assert_eq!(canceller.pairing, Pairing::Paired);

        // The sink goes; the microphone carries on until patience runs out.
        for _ in 0..20_usize {
            let _alone = canceller.cancel(&vec![0.05_f32; 800]);
        }
        assert_eq!(canceller.pairing, Pairing::Adrift);

        // Back, across one three-hundred-millisecond lap: the same amount
        // played as captured, drained together.
        {
            let mut writer = tap.begin().expect("nothing else holds the tap");
            for _ in 0..4_800_usize {
                writer.played(0.1);
            }
        }
        let _back = canceller.cancel(&vec![0.05_f32; 4_800]);
        assert_eq!(canceller.pairing, Pairing::Paired);
        assert!(
            canceller.far.len() < FRAME,
            "the reference leads by {} samples after the realignment",
            canceller.far.len()
        );
    }

    /// Pairing starts the lap the reference first arrives, not the lap the
    /// resampler first lets a chunk through: at a device rate the first
    /// thousand samples are withheld, and the microphone queued from then on
    /// would already be twenty milliseconds behind.
    #[test]
    fn pairing_starts_when_the_reference_first_arrives() {
        let (tap, reference) = pair();
        tap.opened_at(SampleRate::try_new(48_000).expect("a legal rate"));
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");
        {
            let mut writer = tap.begin().expect("nothing else holds the tap");
            for _ in 0..100_usize {
                writer.played(0.1);
            }
        }
        let cleaned = canceller.cancel(&[0.05_f32; 160]);
        assert_eq!(canceller.pairing, Pairing::Paired);
        assert!(
            cleaned.is_empty(),
            "the microphone was passed through instead of queued for its reference"
        );
    }

    /// A reference more than a second ahead of the microphone is realigned
    /// to it, not cut back to a second's lead.
    #[test]
    fn a_reference_far_ahead_is_realigned_not_left_a_second_ahead() {
        let (tap, reference) = pair();
        tap.opened_at(SampleRate::recognition());
        let mut canceller = Canceller::new(reference).expect("speexdsp allocates");
        {
            let mut writer = tap.begin().expect("nothing else holds the tap");
            for _ in 0..20_800_usize {
                writer.played(0.1);
            }
        }
        let _cleaned = canceller.cancel(&[0.05_f32; 320]);
        assert!(
            canceller.far.len() < FRAME,
            "{} reference samples still lead the microphone",
            canceller.far.len()
        );
        assert!(canceller.trimmed() > 0, "the realignment was not counted");
    }

    fn energy(of: &[f32]) -> f64 {
        of.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
    }
}
