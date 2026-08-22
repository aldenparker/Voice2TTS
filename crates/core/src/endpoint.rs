//! Turning a stream of speech probabilities into whole utterances.
//!
//! # Why this is in `core` and the model is not
//!
//! Two things happen when the app listens continuously. A neural network says
//! how likely each 32 ms window is to be speech — that is [`crate::pcm`]-shaped
//! work for `models`, and it needs a downloaded file. And a state machine turns
//! that stream of numbers into "somebody said a sentence, here it is" — which
//! is arithmetic, and every interesting failure lives in it.
//!
//! 0.7 had them in one class, so testing "does a cough trigger an utterance"
//! meant loading Silero. Here the state machine takes the probability as an
//! argument, and every test below runs on a machine that has downloaded
//! nothing.
//!
//! # The pre-roll is not a nicety
//!
//! Detection cannot fire until speech is already underway — it takes a quarter
//! of a second of sustained sound to be sure it is not a key click. By then the
//! first syllable is gone. So windows are kept *before* the trigger and handed
//! over with the utterance: without it, "I can reproduce it" arrives as
//! "reproduce it", every single time.

use std::collections::VecDeque;
use std::time::Duration;

use nutype::nutype;

use crate::pcm::{Pcm, SampleRate};

/// The window size Silero v5 is fixed at, in samples at 16 kHz.
///
/// **Not configurable, and not a preference.** The ONNX input shape is dynamic,
/// so feeding a different size does not error — it silently returns near-zero
/// probabilities for even loud speech. Measured in 0.7: clear speech scored
/// 0.93 with the right window and 0.003 with the wrong one.
pub const WINDOW: usize = 512;

/// How long one window lasts. 32 ms at 16 kHz.
pub const WINDOW_TIME: Duration = Duration::from_millis(32);

/// How likely a window is to be speech.
///
/// Rung 3 of the ladder in [`crate::units`]. A probability outside `0..=1` is
/// not a low confidence, it is a bug in whatever produced it — and one that
/// would quietly disable detection by never crossing a threshold.
#[nutype(
    validate(finite, greater_or_equal = 0.0, less_or_equal = 1.0),
    derive(
        Debug,
        Clone,
        Copy,
        PartialEq,
        PartialOrd,
        Display,
        Default,
        Serialize,
        Deserialize,
        TryFrom
    ),
    default = 0.0
)]
pub struct Probability(f32);

impl Probability {
    /// This window is speech, and there is nothing to be uncertain about.
    ///
    /// Push-to-talk. Somebody holding a key down has told the app what this
    /// window is, and no detector is going to know better.
    #[must_use]
    pub fn certain() -> Self {
        Self::try_new(1.0).unwrap_or_default()
    }

    /// This window is not speech, and there is nothing to be uncertain about.
    ///
    /// The other half of push-to-talk. `Default` is the same value, and this
    /// exists so the call site says which of the two questions it is answering.
    #[must_use]
    pub fn silent() -> Self {
        Self::default()
    }
}

/// When an utterance is considered to have started and finished.
///
/// Built by [`Endpointing::builder`], because every field has a default that
/// was measured and only one or two are ever changed. `bon` makes the builder
/// typestate, so a field that is set twice does not compile.
#[derive(Debug, Clone, Copy, PartialEq, bon::Builder)]
#[non_exhaustive]
pub struct Endpointing {
    /// Above this, a window counts as speech.
    #[builder(default = default_threshold())]
    threshold: Probability,
    /// Sustained speech needed before an utterance starts.
    ///
    /// This is what stops a cough or a key click becoming an utterance, and it
    /// is the reason the pre-roll exists.
    #[builder(default = Duration::from_millis(250))]
    min_speech: Duration,
    /// Trailing quiet that ends an utterance.
    ///
    /// The single number that decides whether the app feels responsive or cuts
    /// people off mid-thought. 600 ms is the 0.7 value and it is a compromise.
    #[builder(default = Duration::from_millis(600))]
    min_silence: Duration,
    /// Audio kept from before the trigger, so the onset is not clipped.
    #[builder(default = Duration::from_millis(300))]
    preroll: Duration,
    /// The longest an utterance may run before it is cut.
    ///
    /// Not a safety valve. Somebody who talks for a minute without a pause
    /// should get a minute of speech, and a recogniser handed a minute of audio
    /// takes a long time and returns worse text. Cutting is the lesser evil,
    /// and the cut is *reported* rather than logged — see [`EndedBecause`].
    #[builder(default = Duration::from_secs(30))]
    longest: Duration,
}

/// The default threshold, as a function because `nutype` has no `const` one.
fn default_threshold() -> Probability {
    Probability::try_new(0.5).unwrap_or_default()
}

impl Default for Endpointing {
    /// The values 0.7 shipped, which were arrived at by use rather than theory.
    fn default() -> Self {
        Self::builder().build()
    }
}

impl Endpointing {
    /// Above this, a window counts as speech.
    #[must_use]
    pub const fn threshold(&self) -> Probability {
        self.threshold
    }

    /// Sustained speech needed before an utterance starts.
    #[must_use]
    pub const fn min_speech(&self) -> Duration {
        self.min_speech
    }

    /// Trailing quiet that ends an utterance.
    #[must_use]
    pub const fn min_silence(&self) -> Duration {
        self.min_silence
    }

    /// Audio kept from before the trigger.
    #[must_use]
    pub const fn preroll(&self) -> Duration {
        self.preroll
    }

    /// The longest an utterance may run.
    #[must_use]
    pub const fn longest(&self) -> Duration {
        self.longest
    }
}

/// Why an utterance stopped when it did.
///
/// Carried with the audio rather than logged. In 0.7 "utterance hit max length;
/// cutting" was a log line, so a user whose sentence was truncated saw a
/// truncated sentence and nothing else — and the interface had no way to say
/// "that was cut, say the rest".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EndedBecause {
    /// They stopped talking. The ordinary case.
    Silence,
    /// It ran past [`Endpointing::longest`] and was cut mid-sentence.
    TooLong,
    /// Listening stopped — the mode changed, or the graph is shutting down.
    Stopped,
}

/// One utterance, and why it ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Utterance {
    audio: Pcm,
    ended: EndedBecause,
}

impl Utterance {
    /// The audio, including the pre-roll before detection fired.
    #[must_use]
    pub const fn audio(&self) -> &Pcm {
        &self.audio
    }

    /// The audio, taken.
    #[must_use]
    pub fn into_audio(self) -> Pcm {
        self.audio
    }

    /// Why it stopped when it did.
    #[must_use]
    pub const fn ended(&self) -> EndedBecause {
        self.ended
    }

    /// Whether the speaker was cut off mid-sentence.
    #[must_use]
    pub const fn was_cut(&self) -> bool {
        matches!(self.ended, EndedBecause::TooLong)
    }
}

/// Turns windows of audio and their probabilities into utterances.
///
/// Fed one [`WINDOW`] at a time. Returns `Some` exactly when an utterance has
/// finished, so a caller is a loop and a `match`, not a state machine of its
/// own.
#[derive(Debug)]
#[non_exhaustive]
pub struct Segmenter {
    rules: Endpointing,
    rate: SampleRate,
    /// Audio held from before the trigger, bounded by `preroll` plus
    /// `min_speech`. Both, because the trigger run itself is `min_speech`
    /// long and shares this queue — with a bound of `preroll` alone, the run
    /// evicted almost everything `preroll` promised to keep.
    before: VecDeque<Vec<f32>>,
    /// Audio since the trigger.
    during: Vec<f32>,
    speaking: bool,
    speech_windows: usize,
    silence_windows: usize,
    /// The last probability seen, for a level meter.
    latest: Probability,
}

impl Segmenter {
    /// A segmenter following these rules, for audio at this rate.
    ///
    /// The rate is taken rather than assumed even though Silero mandates
    /// 16 kHz: the utterance that comes out carries its rate, and a `Pcm` built
    /// with a guessed one is the bug [`crate::pcm`] exists to prevent.
    #[must_use]
    pub fn new(rules: Endpointing, rate: SampleRate) -> Self {
        Self {
            rules,
            rate,
            before: VecDeque::with_capacity(
                windows_in(rules.preroll()) + windows_in(rules.min_speech()),
            ),
            during: Vec::new(),
            speaking: false,
            speech_windows: 0,
            silence_windows: 0,
            latest: Probability::default(),
        }
    }

    /// Whether an utterance is in progress.
    #[must_use]
    pub const fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// The most recent probability, for a level meter.
    #[must_use]
    pub const fn latest(&self) -> Probability {
        self.latest
    }

    /// Everything captured since the trigger, pre-roll included.
    ///
    /// Empty until an utterance is in progress. This is what a caller that
    /// consumes audio *during* an utterance — the streaming loop — seeds its
    /// buffer with at the moment [`Segmenter::is_speaking`] turns true.
    /// Without it that caller starts from the current window alone, and the
    /// utterance's first quarter-second exists only in the [`Utterance`]
    /// that arrives after the words have already been read.
    #[must_use]
    pub fn onset(&self) -> &[f32] {
        &self.during
    }

    /// Feed one window, and take an utterance if that window ended one.
    ///
    /// `window` should be [`WINDOW`] samples. A different length is not
    /// rejected here — the model that produced `speech` is the thing that cares
    /// — but the timing below counts windows, so a caller feeding ragged
    /// blocks gets ragged durations.
    pub fn push(&mut self, window: &[f32], speech: Probability) -> Option<Utterance> {
        self.latest = speech;
        let loud = speech.into_inner() >= self.rules.threshold().into_inner();

        if !self.speaking {
            // Keep it, in case this turns out to have been the start of a
            // sentence. Without this the first syllable of every utterance is
            // lost, because detection cannot fire until speech is under way.
            self.before.push_back(window.to_vec());
            let retained =
                windows_in(self.rules.preroll()) + windows_in(self.rules.min_speech());
            while self.before.len() > retained {
                let _oldest = self.before.pop_front();
            }

            if loud {
                self.speech_windows = self.speech_windows.saturating_add(1);
                if self.speech_windows >= windows_in(self.rules.min_speech()) {
                    self.speaking = true;
                    self.silence_windows = 0;
                    self.during = self.before.iter().flatten().copied().collect();
                    self.before.clear();
                }
            } else {
                self.speech_windows = 0;
            }
            return None;
        }

        self.during.extend_from_slice(window);

        if loud {
            self.silence_windows = 0;
        } else {
            self.silence_windows = self.silence_windows.saturating_add(1);
            if self.silence_windows >= windows_in(self.rules.min_silence()) {
                return self.finish(EndedBecause::Silence);
            }
        }

        if self.during.len() >= self.rate_samples(self.rules.longest()) {
            return self.finish(EndedBecause::TooLong);
        }
        None
    }

    /// End any utterance in progress, because listening is stopping.
    ///
    /// For a listener that pauses for a reason which is not the end of a
    /// sentence — a mode change, say. What was captured *before* the pause is
    /// real speech somebody meant to say, and 0.7 threw it away by calling
    /// `reset()` here; this hands it back.
    ///
    /// The app starting to speak used to be such a reason, and is not any
    /// more: the echo canceller takes the voice back out of what the
    /// microphone hears, so those windows are the room rather than the app,
    /// and both modes now listen straight through their own speech.
    pub fn suspend(&mut self) -> Option<Utterance> {
        let pending = self.finish(EndedBecause::Stopped);
        self.before.clear();
        self.speech_windows = 0;
        self.silence_windows = 0;
        pending
    }

    /// End any utterance in progress, keeping the pre-roll.
    pub fn flush(&mut self) -> Option<Utterance> {
        self.finish(EndedBecause::Stopped)
    }

    /// Forget everything, including anything half-captured.
    ///
    /// The one operation that genuinely discards speech. Distinct from
    /// [`Segmenter::suspend`], which hands it back.
    pub fn forget(&mut self) {
        self.before.clear();
        self.during.clear();
        self.speaking = false;
        self.speech_windows = 0;
        self.silence_windows = 0;
        self.latest = Probability::default();
    }

    /// Close out whatever is in progress.
    fn finish(&mut self, ended: EndedBecause) -> Option<Utterance> {
        if !self.speaking || self.during.is_empty() {
            self.speaking = false;
            return None;
        }
        let audio = Pcm::new(std::mem::take(&mut self.during), self.rate);
        self.speaking = false;
        self.silence_windows = 0;
        self.speech_windows = 0;
        Some(Utterance { audio, ended })
    }

    /// How many samples a duration is, at this segmenter's rate.
    fn rate_samples(&self, how_long: Duration) -> usize {
        let per_second = usize::try_from(self.rate.into_inner()).unwrap_or(16_000);
        how_long
            .as_millis()
            .try_into()
            .map_or(usize::MAX, |millis: usize| {
                millis.saturating_mul(per_second) / 1000
            })
    }
}

/// How many 32 ms windows fit in a duration, at least one.
///
/// At least one because every one of these is a "wait for N of something"
/// counter, and zero would mean the condition is already met — a `min_speech`
/// of zero would make every click an utterance.
pub(crate) fn windows_in(how_long: Duration) -> usize {
    let millis = usize::try_from(how_long.as_millis()).unwrap_or(usize::MAX);
    (millis / usize::try_from(WINDOW_TIME.as_millis()).unwrap_or(32)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sure(value: f32) -> Probability {
        Probability::try_new(value).expect("a legal probability")
    }

    fn segmenter(rules: Endpointing) -> Segmenter {
        Segmenter::new(rules, SampleRate::recognition())
    }

    /// One window's worth of audio, distinguishable from the next by its value.
    fn window(mark: f32) -> Vec<f32> {
        vec![mark; WINDOW]
    }

    /// Feed windows until one produces an utterance, or give up.
    fn feed(
        segmenter: &mut Segmenter,
        how_many: usize,
        speech: f32,
        mark: f32,
    ) -> Option<Utterance> {
        for _ignored in 0..how_many {
            if let Some(done) = segmenter.push(&window(mark), sure(speech)) {
                return Some(done);
            }
        }
        None
    }

    #[test]
    fn a_probability_outside_zero_to_one_cannot_be_held() {
        assert!(Probability::try_new(-0.1).is_err());
        assert!(Probability::try_new(1.1).is_err());
        assert!(
            Probability::try_new(f32::NAN).is_err(),
            "never crosses a threshold"
        );
        assert!(Probability::try_new(0.5).is_ok());
    }

    /// The ordinary case: talk, stop, get a sentence.
    #[test]
    fn speech_followed_by_silence_is_an_utterance() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(
            feed(&mut segmenter, 20, 0.9, 1.0).is_none(),
            "still talking"
        );
        assert!(segmenter.is_speaking());

        let done = feed(&mut segmenter, 40, 0.0, 0.0).expect("silence ends it");
        assert_eq!(done.ended(), EndedBecause::Silence);
        assert!(!done.was_cut());
        assert!(!segmenter.is_speaking());
        assert!(!done.audio().is_empty());
    }

    /// The reason the pre-roll exists. Detection fires a quarter of a second
    /// late, and without this every utterance loses its first syllable:
    /// "I can reproduce it" arrives as "reproduce it".
    #[test]
    fn the_utterance_includes_audio_from_before_it_was_detected() {
        let rules = Endpointing::builder()
            .min_speech(Duration::from_millis(320)) // ten windows
            .preroll(Duration::from_millis(320))
            .build();
        let mut segmenter = segmenter(rules);

        // Ten loud windows marked 1.0 -- the tenth is what triggers, so all ten
        // are "before detection" and must survive.
        assert!(feed(&mut segmenter, 10, 0.9, 1.0).is_none());
        assert!(segmenter.is_speaking(), "ten windows is the threshold");

        let done = feed(&mut segmenter, 40, 0.0, 0.0).expect("silence ends it");
        let kept = done.audio().samples();
        assert!(
            kept.iter()
                .filter(|s| (**s - 1.0).abs() < f32::EPSILON)
                .count()
                >= WINDOW * 9,
            "the onset was clipped: only {} marked samples survived",
            kept.iter()
                .filter(|s| (**s - 1.0).abs() < f32::EPSILON)
                .count()
        );
    }

    /// A cough is loud and short. It must not become an utterance.
    #[test]
    fn a_single_loud_window_is_not_speech() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(segmenter.push(&window(1.0), sure(0.99)).is_none());
        assert!(
            !segmenter.is_speaking(),
            "one window is a click, not a sentence"
        );

        // ...and the counter resets, so a click every second never accumulates
        // into a trigger.
        for _ignored in 0..20_u8 {
            let _quiet = segmenter.push(&window(0.0), sure(0.0));
            let _click = segmenter.push(&window(1.0), sure(0.99));
        }
        assert!(!segmenter.is_speaking(), "clicks accumulated into speech");
    }

    /// Somebody who does not pause gets cut, and is told so. In 0.7 this was a
    /// log line, so the sentence simply stopped.
    #[test]
    fn an_endless_utterance_is_cut_and_says_so() {
        let rules = Endpointing::builder()
            .longest(Duration::from_millis(512))
            .min_silence(Duration::from_mins(1))
            .build();
        let mut segmenter = segmenter(rules);

        let done = feed(&mut segmenter, 200, 0.9, 1.0).expect("it has to end somewhere");
        assert_eq!(done.ended(), EndedBecause::TooLong);
        assert!(done.was_cut(), "the interface has to be able to say so");
    }

    /// The 0.7 bug in `suspend`. Speech captured before the app started
    /// speaking is real, and `reset()` threw it away.
    #[test]
    fn suspending_hands_back_what_was_already_captured() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(feed(&mut segmenter, 20, 0.9, 1.0).is_none());
        assert!(segmenter.is_speaking());

        let pending = segmenter.suspend().expect("they had said something");
        assert_eq!(pending.ended(), EndedBecause::Stopped);
        assert!(!pending.audio().is_empty(), "the words were thrown away");
        assert!(!segmenter.is_speaking());
    }

    /// `preroll` promises audio from *before* the trigger. The trigger run is
    /// itself `min_speech` long and shares the retained windows, so with a
    /// bound of `preroll` alone it evicted all but ~64 ms of what was
    /// promised. Retention has to cover both.
    #[test]
    fn the_preroll_survives_the_trigger_run() {
        let rules = Endpointing::builder()
            .min_speech(Duration::from_millis(256)) // eight windows
            .preroll(Duration::from_millis(256)) // eight more
            .build();
        let mut segmenter = segmenter(rules);

        // Quiet audio marked 2.0 — a soft first syllable the detector missed.
        // Then eight loud windows trigger.
        assert!(feed(&mut segmenter, 8, 0.0, 2.0).is_none());
        assert!(feed(&mut segmenter, 8, 0.9, 1.0).is_none());
        assert!(segmenter.is_speaking());

        let done = feed(&mut segmenter, 40, 0.0, 0.0).expect("silence ends it");
        let quiet_kept = done
            .audio()
            .samples()
            .iter()
            .filter(|s| (**s - 2.0).abs() < f32::EPSILON)
            .count();
        assert!(
            quiet_kept >= WINDOW * 8,
            "only {quiet_kept} pre-trigger samples survived of {}",
            WINDOW * 8
        );
    }

    /// What a caller that consumes audio during an utterance needs at the
    /// moment of the trigger: everything captured so far, exactly once.
    #[test]
    fn the_onset_is_everything_captured_at_the_trigger() {
        let rules = Endpointing::builder()
            .min_speech(Duration::from_millis(256))
            .preroll(Duration::from_millis(256))
            .build();
        let mut segmenter = segmenter(rules);

        assert!(feed(&mut segmenter, 8, 0.0, 2.0).is_none());
        assert!(segmenter.onset().is_empty(), "no onset before the trigger");
        assert!(feed(&mut segmenter, 8, 0.9, 1.0).is_none());
        assert!(segmenter.is_speaking());

        let onset = segmenter.onset();
        assert_eq!(
            onset.len(),
            WINDOW * 16,
            "the pre-roll plus the trigger run"
        );
        assert!(
            (onset.first().copied().unwrap_or(0.0) - 2.0).abs() < f32::EPSILON,
            "it starts with the pre-roll"
        );
        assert!((onset.last().copied().unwrap_or(0.0) - 1.0).abs() < f32::EPSILON);
    }

    /// And suspending when nobody was talking is not an utterance of silence.
    #[test]
    fn suspending_mid_silence_produces_nothing() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(feed(&mut segmenter, 20, 0.0, 0.0).is_none());
        assert!(segmenter.suspend().is_none());
    }

    /// `forget` is the one operation that discards speech, and it has to be
    /// distinguishable from `suspend`, which does not.
    #[test]
    fn forgetting_is_not_the_same_as_suspending() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(feed(&mut segmenter, 20, 0.9, 1.0).is_none());
        segmenter.forget();
        assert!(!segmenter.is_speaking());
        assert!(segmenter.flush().is_none(), "nothing was kept, on purpose");
    }

    /// A zero counter would mean "the condition is already met", which for
    /// `min_speech` makes every click an utterance.
    #[test]
    fn a_duration_shorter_than_a_window_still_counts_as_one() {
        assert_eq!(windows_in(Duration::ZERO), 1);
        assert_eq!(windows_in(Duration::from_millis(1)), 1);
        assert_eq!(windows_in(Duration::from_millis(320)), 10);
    }

    /// The utterance carries the rate it was captured at, so nothing
    /// downstream has to guess.
    #[test]
    fn the_utterance_knows_its_own_rate() {
        let mut segmenter = segmenter(Endpointing::default());
        assert!(feed(&mut segmenter, 20, 0.9, 1.0).is_none());
        let done = feed(&mut segmenter, 40, 0.0, 0.0).expect("silence ends it");
        assert_eq!(done.audio().rate(), SampleRate::recognition());
    }
}
