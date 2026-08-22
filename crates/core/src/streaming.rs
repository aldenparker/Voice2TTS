//! Recognising while somebody is still speaking.
//!
//! Sentence mode waits for a pause and recognises the whole utterance. That is
//! right when getting the words correct matters most, and it is what the app
//! does by default. This is the other choice: re-read a growing buffer every
//! half second, and release whatever two consecutive passes agree on.
//!
//! Agreement is the signal that the recogniser has stopped changing its mind
//! about the early part of the buffer. **You cannot un-speak a word**, so
//! nothing is released until two passes have said the same thing. That rule is
//! LocalAgreement-2, and [`agreed`] is all of it.
//!
//! # What 0.7 measured, and why it is re-measured
//!
//! 0.7's spike, on 28.5 s of varied speech:
//!
//! | | |
//! |---|---|
//! | GPU against CPU | 0.51× realtime against 0.49× — **the GPU does not help** |
//! | cost per second of buffer | ~35 ms on CUDA, ~17 ms + 269 ms fixed on CPU |
//! | a pass exceeds a 1 s interval at | ~29 s (GPU) or ~43 s (CPU) of unbroken speech |
//! | mean commit lag | 2.2 s |
//!
//! Those were measured against Python's overhead and are not inherited. What
//! *is* inherited is the shape of the finding, and it is the one that matters:
//! **cost grows with buffer length and runs away**. Past the crossover the
//! buffer grows faster than it can be read and the lag comes back worse than it
//! started. Trimming is therefore mandatory rather than an optimisation.
//!
//! The first row is **not** inherited, and re-measuring it was worth the day.
//! 0.7 concluded that decoding is a chain of small dependent steps with nothing
//! for a GPU to bite on, and wrote down that streaming is not a GPU feature.
//! That conclusion was about Python: with the interpreter between every step,
//! the device the arithmetic happened on barely showed. Measured here it is the
//! largest single difference in the whole app — see the table below.
//!
//! # What 0.8 measures
//!
//! One pass over a buffer of the stated length, one binary, one recording, one
//! afternoon. Windows, 32 hardware threads with sixteen given to the model, an
//! RTX 5080, beam 1, oneDNN. Each device at its own default precision — int8 on
//! the processor, float16 on the card — because that is what the app actually
//! runs. Re-runnable: `crates/models/tests/streaming_cost.rs`.
//!
//! First as it was when the encoder was fed thirty seconds whatever the buffer
//! held, because that table decided the first shape of this module and the
//! reasoning is worth keeping:
//!
//! | buffer | `base.en` CPU | `base.en` CUDA | `small` CUDA |
//! |---|---|---|---|
//! | 2 s | 349 ms | 21 ms | 46 ms |
//! | 5 s | 419 ms | 43 ms | 89 ms |
//! | 10 s | 496 ms | 80 ms | 152 ms |
//! | 15 s | 594 ms | 122 ms | 224 ms |
//! | 20 s | 646 ms | 154 ms | 292 ms |
//! | 30 s | 805 ms | 212 ms | 427 ms |
//!
//! **The card is four to sixteen times faster, and it changes which model you
//! can stream with.** `small` on the card is three times quicker than `base.en`
//! on sixteen processor threads — so a machine with a GPU should be running the
//! better model, not the same one sooner. The first pass on the card costs
//! about half a second more than the rest while cuBLAS warms up; every one
//! after it is the number above.
//!
//! Read as a line, that table is **a fixed cost plus a marginal one** — about
//! 400 ms + 19 ms per second of buffer for `base.en`, about 1200 ms + 56 ms
//! for `small` — and `small` on the processor, at 1226 ms for two seconds of
//! buffer, could not stream at all. The fixed part was the encoder: Whisper's
//! encoder is trained on thirty seconds, every reference implementation pads
//! to thirty, and so did this one, so a two-second buffer cost almost as much
//! as a twenty-second one.
//!
//! It does not have to be padded. `CTranslate2` takes a shorter input and
//! slices its position table to fit; what the decoder needs is a couple of
//! seconds of silence after the words, not thirty (`voice2tts_models::whisper`
//! has the why and the runaway that too little tail produces, and
//! `crates/models/tests/short_input.rs` is the proof the words survive). Fed
//! the audio plus two seconds, the same machine, the same recording, the
//! processor:
//!
//! | buffer | `base.en` CPU | `small` CPU |
//! |---|---|---|
//! | 2 s | 77 ms | 201 ms |
//! | 5 s | 189 ms | 434 ms |
//! | 10 s | 334 ms | 1019 ms |
//! | 15 s | 569 ms | 1568 ms |
//! | 20 s | 902 ms | 2257 ms |
//!
//! **About 40 ms per second of buffer for `base.en`, 100 ms for `small`, and
//! almost nothing fixed.** `small` streams on a processor now — a seven-second
//! buffer costs about 600 ms — which is the sentence the first table said
//! could not be written. The card was not re-measured for the second table:
//! this build has no CUDA in it, and the card paid the same padding, so the
//! ratio should be no worse. Both tables carry `cargo test`'s debug profile
//! on the Rust side (the spectrogram) and `CTranslate2`'s release build for
//! the model; a shipped binary's Rust side is quicker.
//!
//! A cost that is linear in the buffer changes what trimming is *for*. It is
//! no longer a cliff to stay behind; it is the dial that sets how long a pass
//! takes, and [`Progressive::target_buffer`] turns it from the measured cost.
//!
//! ## What that means for the interval
//!
//! The interval is a **floor of half a second**, not a promise every machine
//! has to keep. Each pass is timed, and the next is due after the interval or
//! after the pass's own time divided by `Streaming::target`, whichever is
//! longer ([`Progressive::next_pass_in`]). So `base.en` over seven seconds
//! (~250 ms) re-reads every half second, `small` over the same (~600 ms)
//! every second, and a processor that is busy re-reads less often rather than
//! falling behind. The buffer is bounded by [`Progressive::target_buffer`],
//! so "falling behind" is bounded too: the lag is a pass or two, and it stays
//! there.
//!
//! The first version stopped the stage after three over-budget passes and
//! told the person to choose sentence mode. That was a collapse where a
//! degrade was available — and the machine it was reached on was a 32-thread
//! processor running `small`, which could not stream only because the encoder
//! was being fed thirty seconds. Now the stage says once, in one line, what
//! pace it is managing and on what device ([`Progressive::lagging`]), and
//! carries on.
//!
//! One floor for both devices, and that is a deliberate choice rather than an
//! oversight. A card could re-read at a quarter second; making the floor
//! depend on the device would mean two latencies to reason about, two sets of
//! numbers to keep true, and a mode that behaves differently on the machine
//! somebody is describing to you than on the one you are testing. The
//! adaptive trim in [`Progressive::target_buffer`] already spends the card's
//! speed the useful way: it keeps a longer buffer, so more context settles
//! the words, rather than re-reading a short one more often.
//!
//! ## The finding that was not about this module at all
//!
//! The first numbers were four to ten times worse, and nothing here was wrong.
//! `ct2rs` builds `CTranslate2` with no OpenMP and no oneDNN, and `CTranslate2`
//! defaults to four threads when nobody says otherwise. Two feature flags and
//! one `Config` field, all documented where they are set, moved `base.en` over
//! thirty seconds from 8219 ms to 959 ms.
//!
//! It is written here because M5 is where it was found and because it is the
//! reason the numbers above are worth anything. The moral is the ordinary one:
//! **a default is a decision somebody else made about your app.**
//!
//! # What was said carries into the next stretch
//!
//! A stretch ends — a pause, or a buffer that outgrew its target — and the
//! next one starts with an empty buffer. Without help the recogniser starts
//! cold each time and forgets how it spelled the name it heard ten seconds
//! ago. So [`Progressive`] keeps the last [`CONTEXT_CHARS`] characters of
//! everything it has handed on, across stretches, and the stage gives that to
//! the recogniser as the previous text (`whisper_streaming` does the same,
//! with the same two hundred characters). Only words that were *released*
//! count: a prompt made of an unstable hypothesis would teach the model its
//! own mistakes.
//!
//! # A stretch that outgrows its target is cut at a pause
//!
//! When the buffer passes [`Progressive::target_buffer`] something has to go.
//! The first version ended the stretch wherever the clock happened to be —
//! mid-word as often as not — released the last hypothesis's tail as final,
//! and started the next buffer on the second half of the word. Now the stage
//! keeps a [`Pauses`] beside the segmenter: the end of the most recent quiet
//! run of at least [`Streaming::pause_to_cut`], as an offset into the buffer.
//! Everything before that point is finished as its own stretch — one pass,
//! released — and everything after it carries on as the new buffer, so the
//! cut falls in silence and no word is split. `whisper_streaming` trims at
//! the timestamp of the last committed sentence; with no timestamps in play,
//! the nearest pause is the honest equivalent. Only when no pause is known
//! does the stretch end where it stands, as before.
//!
//! # Why this is in `core`
//!
//! Everything here is a function of words and durations. The recogniser is the
//! caller's problem, so "does a word get spoken twice" is testable on a machine
//! that has downloaded nothing — and that is the question with the bugs in it.

use std::time::Duration;

use nutype::nutype;

use crate::endpoint::{Probability, windows_in};

/// How much released text is kept as context for the next pass.
///
/// Two hundred characters, `whisper_streaming`'s figure: enough to carry a
/// name and the shape of the sentence, short enough that a mishearing ages
/// out of the prompt within a few phrases.
pub const CONTEXT_CHARS: usize = 200;

/// Characters that end a sentence, for a natural place to stop.
const ENDINGS: [char; 6] = ['.', '!', '?', '。', '！', '？'];

/// Characters that end a clause, for when a sentence runs long.
const PAUSES: [char; 6] = [',', ';', ':', '、', '；', '：'];

/// Characters that may follow either and still belong to the word.
const TRAILING: [char; 8] = ['"', '\'', ')', ']', '»', '”', '’', '」'];

/// The words two consecutive passes both start with.
///
/// LocalAgreement-2, entire. Pure, and a function rather than a few lines
/// inside a loop because it is the one rule that decides whether a word can be
/// spoken — everything else in this module is bookkeeping.
#[must_use]
pub fn agreed<'a>(previous: &[&'a str], current: &[&'a str]) -> Vec<&'a str> {
    previous
        .iter()
        .zip(current)
        .take_while(|(before, now)| before == now)
        .map(|(_, now)| *now)
        .collect()
}

/// How many words can be spoken now, ending on a sentence break.
///
/// Zero when there is no break yet, so the caller holds the words. A sentence
/// read out in fragments loses its intonation and sounds like a machine reading
/// a list; waiting for a break costs a little latency and buys back the prosody.
#[must_use]
pub fn sentence_break(words: &[&str]) -> usize {
    break_at(words, &ENDINGS)
}

/// How many words can be spoken now, ending on a clause break.
///
/// Used when a sentence runs long. Somebody who talks for twenty seconds
/// without a full stop should still hear something come out.
#[must_use]
pub fn clause_break(words: &[&str]) -> usize {
    break_at(words, &PAUSES)
}

/// The last word ending in one of these, as a count.
fn break_at(words: &[&str], on: &[char]) -> usize {
    words
        .iter()
        .rposition(|word| {
            word.trim_end_matches(|c| TRAILING.contains(&c))
                .chars()
                .next_back()
                .is_some_and(|last| on.contains(&last))
        })
        .map_or(0, |at| at.saturating_add(1))
}

/// The letters of a word, lowered, with punctuation and spacing gone.
///
/// What two transcripts of the same speech agree on even when they tokenise
/// it differently: "Fox." and "fox" and the "fox" inside "quickfox" are the
/// same letters.
fn letters(word: &str) -> String {
    word.chars()
        .filter(|letter| letter.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// How many of `words` the letters of `spoken` cover, from the start.
///
/// `Some(n)` when `spoken`, run together, opens `words` run together — or
/// when `words` run together opens `spoken`, the transcript having come back
/// shorter — and `n` is the count of words inside that span, a straddling
/// word included. `None` when the letters disagree: a spoken word has been
/// rewritten, and position is all that is left to go on.
pub fn covered(spoken: &[&str], words: &[&str]) -> Option<usize> {
    let said: String = spoken.iter().map(|word| letters(word)).collect();
    if said.is_empty() {
        return Some(0);
    }
    let mut seen = String::new();
    for (index, word) in words.iter().enumerate() {
        seen.push_str(&letters(word));
        if seen.len() >= said.len() {
            return seen.starts_with(&said).then_some(index.saturating_add(1));
        }
    }
    said.starts_with(&seen).then_some(words.len())
}

/// How many of `words` the longest tail of `carried` covers, from the start.
///
/// After a cut the next stretch's transcript begins somewhere inside what
/// was carried — wherever the pause fell — so the match is the longest
/// suffix of the carry that opens it. Zero when none does: the stretch
/// starts with words nobody has heard.
fn tail_that_opens(carried: &[String], words: &[&str]) -> usize {
    (0..carried.len())
        .find_map(|from| {
            let tail: Vec<&str> = carried
                .get(from..)
                .unwrap_or(&[])
                .iter()
                .map(String::as_str)
                .collect();
            covered(&tail, words).filter(|count| *count > 0)
        })
        .unwrap_or(0)
}

/// The spoken words that lie past the head's transcript.
///
/// Empty unless the head's letters open the spoken letters — every word of
/// the head has been said and the speaking went on past it. A spoken word
/// straddling the head's end is counted as beyond it, since half of it will
/// be heard again.
fn spoken_beyond(spoken: &[String], head: &[String]) -> Vec<String> {
    let head_letters: String = head.iter().map(|word| letters(word)).collect();
    let said: String = spoken.iter().map(|word| letters(word)).collect();
    if !said.starts_with(&head_letters) || said.len() <= head_letters.len() {
        return Vec::new();
    }
    let mut seen = 0_usize;
    let mut beyond = Vec::new();
    for word in spoken {
        let length = letters(word).len();
        if seen.saturating_add(length) > head_letters.len() {
            beyond.push(word.clone());
        }
        seen = seen.saturating_add(length);
    }
    beyond
}

/// A fraction of something, more than none of it and at most all of it.
///
/// What `Streaming`'s target is: the share of the interval one pass may take.
/// A bare `f32` here needed a defensive `.max(0.05)` at every use to keep a
/// zero from dividing; a `Share` cannot be zero, so the uses say what they
/// mean.
#[nutype(
    validate(finite, greater = 0.0, less_or_equal = 1.0),
    derive(Debug, Clone, Copy, PartialEq, PartialOrd, Display, Default),
    default = 0.6
)]
pub struct Share(f32);

/// When to read the buffer again, and how much of it to keep.
///
/// Built by [`Streaming::builder`]: every field has a measured default and only
/// one or two are ever changed.
#[derive(Debug, Clone, Copy, PartialEq, bon::Builder)]
#[non_exhaustive]
pub struct Streaming {
    /// How often to re-read the buffer, at the fastest.
    ///
    /// A word needs two agreeing passes before it can be spoken, so this is
    /// paid **twice** on every phrase — it is the single biggest lever on how
    /// far behind the speaker the app runs. 0.7 measured the text ready 0.9 s
    /// after the sentence ended at a 1 s interval, and 0.5 s after at half
    /// that, for 27% of one core rather than 13%.
    ///
    /// Half a second, and a **floor** rather than a promise: the time a pass
    /// actually takes sets the real pace ([`Progressive::next_pass_in`]), so
    /// a machine whose passes do not fit re-reads less often instead of being
    /// declared unable. The first version made this one second because, with
    /// the encoder padded to thirty seconds, no processor could fit a pass
    /// inside half of one; the module documentation has both tables.
    #[builder(default = Duration::from_millis(500))]
    interval: Duration,
    /// The longest buffer ever kept, whatever the measured cost says.
    ///
    /// A hard ceiling over the adaptive target, so a machine that measures one
    /// wildly optimistic pass cannot decide to keep a minute of audio.
    #[builder(default = Duration::from_secs(15))]
    longest: Duration,
    /// The tail the adaptive target always leaves room for:
    /// [`Progressive::target_buffer`] never falls below this plus two seconds.
    ///
    /// The tail is where the unstable text lives, and a target that could
    /// shrink into it would throw away the context the recogniser needs to
    /// settle the words just before it. Where a cut actually falls is
    /// [`Pauses`]'s business.
    #[builder(default = Duration::from_secs(5))]
    keep_tail: Duration,
    /// What fraction of the interval one pass should take.
    ///
    /// The slack absorbs the variation between passes: decode time depends on
    /// how much was *said*, not only on how long the buffer is, and identical
    /// buffers differ by about a third. It sets the pace the other way too:
    /// when a pass takes longer than its share, the next is due after
    /// pass-time divided by this ([`Progressive::next_pass_in`]).
    #[builder(default)]
    target: Share,
    /// How many words must pile up before a clause break counts.
    ///
    /// Below this, waiting for a full stop is worth the delay.
    #[builder(default = 12)]
    clause_after: usize,
    /// How long a quiet run has to be before the buffer may be cut at its end.
    ///
    /// Shorter than the segmenter's `min_silence` — that one ends the
    /// utterance — and longer than the gap inside a word. Two hundred
    /// milliseconds is a breath between phrases; see [`Pauses`].
    #[builder(default = Duration::from_millis(200))]
    pause_to_cut: Duration,
}

impl Default for Streaming {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl Streaming {
    /// How often to re-read the buffer, at the fastest.
    #[must_use]
    pub const fn interval(&self) -> Duration {
        self.interval
    }

    /// The hard ceiling on buffer length.
    #[must_use]
    pub const fn longest(&self) -> Duration {
        self.longest
    }

    /// The tail the target buffer always leaves room for.
    #[must_use]
    pub const fn keep_tail(&self) -> Duration {
        self.keep_tail
    }

    /// How long a quiet run has to be before the buffer may be cut at its end.
    #[must_use]
    pub const fn pause_to_cut(&self) -> Duration {
        self.pause_to_cut
    }
}

/// Where the buffer can be cut without cutting a word: the end of the most
/// recent pause long enough to count.
///
/// The segmenter carries an utterance through any quiet shorter than its
/// `min_silence`. This watches the same windows, with the same threshold, and
/// remembers where the most recent quiet run of at least
/// [`Streaming::pause_to_cut`] ended, as a sample offset into the stage's
/// buffer. A stretch that outgrows its target is split *there* — see the
/// module doc — rather than wherever the clock happened to be.
#[derive(Debug)]
#[non_exhaustive]
pub struct Pauses {
    threshold: Probability,
    /// Windows of quiet that make a pause.
    needed: usize,
    /// Quiet windows seen in a row, so far.
    quiet_run: usize,
    /// The buffer length at the end of the most recent pause, if any.
    cut_at: Option<usize>,
}

impl Pauses {
    /// Watch for pauses of at least `at_least`, counting a window as quiet
    /// when its speech probability is under `threshold` — the segmenter's
    /// own threshold, so the two never disagree about what silence is.
    #[must_use]
    pub fn new(threshold: Probability, at_least: Duration) -> Self {
        Self {
            threshold,
            needed: windows_in(at_least),
            quiet_run: 0,
            cut_at: None,
        }
    }

    /// One window was appended to the buffer, which is now `buffer_len`
    /// samples long, and the detector gave it this probability of speech.
    pub fn saw(&mut self, speech: Probability, buffer_len: usize) {
        if speech.into_inner() >= self.threshold.into_inner() {
            self.quiet_run = 0;
            return;
        }
        self.quiet_run = self.quiet_run.saturating_add(1);
        if self.quiet_run >= self.needed {
            // The END of the quiet so far: as the pause goes on, the cut
            // moves with it, and stays where it was once speech resumes.
            self.cut_at = Some(buffer_len);
        }
    }

    /// Where to cut: the end of the most recent pause, if one has been seen.
    #[must_use]
    pub const fn cut_at(&self) -> Option<usize> {
        self.cut_at
    }

    /// The buffer was cut, cleared, or the utterance ended: every offset is
    /// stale, and the next pause is counted afresh.
    pub const fn forget(&mut self) {
        self.quiet_run = 0;
        self.cut_at = None;
    }
}

/// What one pass produced.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Passed {
    /// Stable text that ends on a break and is ready to say.
    ///
    /// Empty when nothing new has settled, which is most passes.
    speakable: String,
    /// Everything two passes agree on, whether or not it reached a break —
    /// including the words released as `speakable` this pass.
    settled: String,
    /// Text still moving. Shown to a person, never spoken.
    unstable: String,
}

impl Passed {
    /// Stable text ending on a break, ready to say.
    #[must_use]
    pub fn speakable(&self) -> &str {
        &self.speakable
    }

    /// Everything two passes agree on, whether or not it reached a break.
    #[must_use]
    pub fn settled(&self) -> &str {
        &self.settled
    }

    /// Text still moving. Shown, never spoken.
    #[must_use]
    pub fn unstable(&self) -> &str {
        &self.unstable
    }

    /// Whether this pass produced anything to say.
    #[must_use]
    pub const fn has_speech(&self) -> bool {
        !self.speakable.is_empty()
    }
}

/// The state a streaming session carries between passes.
///
/// Fed the transcript of each pass; returns what may be spoken. It never
/// returns the same word twice, which is the property the whole mode rests on:
/// a word that is spoken and then contradicted cannot be taken back.
///
/// # Spoken words are found by their letters, not counted
///
/// Every pass is a fresh transcript of the whole buffer, and the recogniser
/// does not tokenise the same speech the same way twice: "twenty five" comes
/// back as "25", "can not" as "cannot". The first version found what was new
/// by *counting* — everything past the number of words already settled — so a
/// re-tokenised prefix shifted the count and a word was dropped or said twice.
/// Now the spoken words are located in each transcript by their letters
/// ([`covered`]); counting is only the fallback for a transcript that has
/// rewritten something already said aloud, where the letters cannot match.
#[derive(Debug)]
#[non_exhaustive]
pub struct Progressive {
    rules: Streaming,
    /// The previous pass's words, for the agreement test.
    previous: Vec<String>,
    /// Every word handed to the voice in this stretch, in order.
    spoken: Vec<String>,
    /// Words two passes agreed on that have not reached a break.
    ///
    /// What [`Progressive::finish`] falls back to when the final pass heard
    /// nothing: silence must not erase them.
    held: Vec<String>,
    /// Spoken words that will be heard again at the start of the next stretch.
    ///
    /// Set by [`Progressive::cut`]. The audio after a pause becomes the next
    /// stretch and is re-read from its first sample, so any sentence already
    /// spoken from it comes back at the head of that stretch's first
    /// transcript. Matched there once, by letters, and then forgotten.
    carry: Vec<String>,
    /// Measured seconds of work per second of buffer.
    ///
    /// Measured rather than assumed, because it varies more than any constant
    /// could cover: 0.7 found `base.en` at ~35 ms per second and `small.en` at
    /// ~100 ms. A fixed trim point that suits one starves the other.
    cost_per_second: f32,
    /// How long a pass typically takes, in seconds, smoothed.
    ///
    /// Zero until the first pass is measured. What [`Progressive::next_pass_in`]
    /// paces from.
    pass_time: f32,
    /// The tail of everything handed on so far, for the recogniser's prompt.
    ///
    /// Kept across stretches — it is the one thing [`Progressive::finish`]
    /// does not forget — and bounded at [`CONTEXT_CHARS`].
    context: String,
}

/// What a stretch's head held when the buffer was cut at a pause.
///
/// Told to [`Progressive::cut`] by the stage, which is the only thing that
/// knows whether the head's own pass produced a transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// The head was read: its transcript is the previous pass.
    Read,
    /// The head was silence or too short to read: the previous pass is still
    /// the whole buffer's, and nothing in it can be released as the head's.
    Silent,
}

impl Progressive {
    /// A session following these rules.
    #[must_use]
    pub const fn new(rules: Streaming) -> Self {
        Self {
            rules,
            previous: Vec::new(),
            spoken: Vec::new(),
            held: Vec::new(),
            carry: Vec::new(),
            // Seeded pessimistically, so the first few passes are cautious.
            cost_per_second: 0.10,
            pass_time: 0.0,
            context: String::new(),
        }
    }

    /// Words two passes agreed on that have not been handed to the voice.
    #[must_use]
    pub fn held(&self) -> &[String] {
        &self.held
    }

    /// The measured cost, in seconds of work per second of buffer.
    #[must_use]
    pub const fn cost_per_second(&self) -> f32 {
        self.cost_per_second
    }

    /// Take one pass's transcript and say what may be spoken.
    ///
    /// `took` is how long the pass ran, and `buffered` how much audio it read;
    /// together they update the measured cost that decides trimming.
    pub fn push(&mut self, transcript: &str, took: Duration, buffered: Duration) -> Passed {
        self.measure(took, buffered);

        let words: Vec<&str> = transcript.split_whitespace().collect();
        let stable_count = {
            let before: Vec<&str> = self.previous.iter().map(String::as_str).collect();
            agreed(&before, &words).len()
        };
        let stable = words.get(..stable_count).unwrap_or(&[]);
        let skip = self.already_spoken_in(stable);
        let waiting: Vec<&str> = stable.get(skip..).unwrap_or(&[]).to_vec();
        self.previous = words.iter().map(|word| (*word).to_owned()).collect();

        // A sentence break is worth waiting for; a clause break will do once
        // enough words have piled up that waiting longer is worse.
        let mut take = sentence_break(&waiting);
        if take == 0 && waiting.len() >= self.rules.clause_after {
            take = clause_break(&waiting);
        }

        let speakable = waiting.get(..take).unwrap_or(&[]).join(" ");
        let settled = waiting.join(" ");
        let unstable = words.get(stable_count..).unwrap_or(&[]).join(" ");
        self.spoken
            .extend(waiting.iter().take(take).map(|word| (*word).to_owned()));
        // A pass that agreed on nothing leaves the held words alone: it may
        // be silence, and silence must not erase them.
        if stable_count > 0 {
            self.held = waiting
                .iter()
                .skip(take)
                .map(|word| (*word).to_owned())
                .collect();
        }
        self.remember(&speakable);

        Passed {
            speakable,
            settled,
            unstable,
        }
    }

    /// Release the rest of the utterance and forget it.
    ///
    /// Called when the speaker stops. What comes out is the *final
    /// hypothesis's* tail, not merely what two passes agreed on: the last
    /// pass ran on the endpoint-confirmed buffer, so its unstable words are
    /// the best knowledge there will ever be, and holding them back for an
    /// agreement that can no longer happen is how the last second of every
    /// utterance went missing. When the final pass heard nothing at all, the
    /// held words are the fallback — silence must not erase them.
    ///
    /// The forgetting lives *inside* this method rather than beside it
    /// because every caller either paired release with reset or was a bug:
    /// one release-without-reset shipped, and re-spoke the whole utterance
    /// on the next stretch. The measured cost survives — it is a property of
    /// the model and the machine, not of one utterance.
    pub fn finish(&mut self) -> String {
        let last = self.unspoken_tail();
        self.forget_the_stretch();
        self.carry.clear();
        last
    }

    /// The buffer was cut at a pause: the head is finished as its own
    /// stretch, and the tail carries on as the next one.
    ///
    /// Releases what the head holds that has not been spoken, as
    /// [`Progressive::finish`] would — and then, unlike `finish`, keeps the
    /// spoken words that lie *beyond* the head. The tail is about to be
    /// re-read from its first sample, so a sentence already spoken from it
    /// comes back at the front of the next stretch's transcript; carried
    /// across and matched there once, it cannot be said again. The first
    /// version finished at a cut as at an utterance end, and a sentence
    /// spoken past the last pause was spoken twice.
    ///
    /// A head the recogniser heard nothing in ([`Head::Silent`]) has no
    /// transcript of its own: nothing is released, because the previous pass
    /// still describes the whole buffer and its unspoken words are in the
    /// tail — which is about to be heard again — and everything spoken is
    /// carried.
    pub fn cut(&mut self, head: Head) -> String {
        let last = match head {
            Head::Read => {
                let head_words = self.previous.clone();
                let last = self.unspoken_tail();
                self.carry = spoken_beyond(&self.spoken, &head_words);
                last
            }
            Head::Silent => {
                self.carry = std::mem::take(&mut self.spoken);
                String::new()
            }
        };
        self.forget_the_stretch();
        last
    }

    /// The previous pass's words that have not been handed to the voice, or
    /// the held words when that pass heard nothing.
    fn unspoken_tail(&mut self) -> String {
        let previous = std::mem::take(&mut self.previous);
        if previous.is_empty() {
            return self.held.join(" ");
        }
        let words: Vec<&str> = previous.iter().map(String::as_str).collect();
        let skip = self.already_spoken_in(&words);
        let tail = words.get(skip..).unwrap_or(&[]).join(" ");
        self.remember(&tail);
        tail
    }

    /// Nothing of this stretch's words survives into the next.
    fn forget_the_stretch(&mut self) {
        self.previous.clear();
        self.spoken.clear();
        self.held.clear();
    }

    /// How many of `words` have already been handed to the voice.
    ///
    /// By letters first: the spoken words, run together, are looked for at
    /// the start of `words` run together, and every word inside that span is
    /// skipped — a word straddling its end included, since half of it has
    /// been said and saying the whole is saying it twice. When a transcript
    /// has rewritten a spoken word the letters no longer match, and the
    /// count of spoken words is the fallback, as the first version always
    /// did. A carry from a cut is matched here once, by the longest tail of
    /// it that opens `words`, and becomes the spoken prefix from then on.
    fn already_spoken_in(&mut self, words: &[&str]) -> usize {
        if words.is_empty() {
            return 0;
        }
        if !self.carry.is_empty() {
            let carried = std::mem::take(&mut self.carry);
            let skip = tail_that_opens(&carried, words);
            self.spoken = words
                .get(..skip)
                .unwrap_or(&[])
                .iter()
                .map(|word| (*word).to_owned())
                .collect();
            return skip;
        }
        let spoken: Vec<&str> = self.spoken.iter().map(String::as_str).collect();
        covered(&spoken, words).unwrap_or_else(|| self.spoken.len().min(words.len()))
    }

    /// The tail of everything handed on so far: the recogniser's prompt.
    #[must_use]
    pub fn context(&self) -> &str {
        &self.context
    }

    /// Add released words to the context and keep only the last
    /// [`CONTEXT_CHARS`] characters, cut on a character boundary.
    fn remember(&mut self, released: &str) {
        let released = released.trim();
        if released.is_empty() {
            return;
        }
        if !self.context.is_empty() {
            self.context.push(' ');
        }
        self.context.push_str(released);
        let over = self.context.chars().count().saturating_sub(CONTEXT_CHARS);
        if over > 0 {
            let keep_from = self
                .context
                .char_indices()
                .nth(over)
                .map_or(self.context.len(), |(at, _)| at);
            self.context.drain(..keep_from);
        }
    }

    /// How much audio can be re-read inside the interval, as measured.
    ///
    /// This is what keeps the mode working across a fourfold difference in
    /// model cost. Clamped below so there is always enough context to settle
    /// the recent words, and above by [`Streaming::longest`].
    #[must_use]
    pub fn target_buffer(&self) -> Duration {
        let affordable = self.rules.interval.as_secs_f32() * self.rules.target.into_inner()
            / self.cost_per_second.max(0.001);
        let floor = self.rules.keep_tail.as_secs_f32() + 2.0;
        let ceiling = self.rules.longest.as_secs_f32();
        Duration::from_secs_f32(affordable.clamp(floor.min(ceiling), ceiling))
    }

    /// Whether the buffer has grown past what can be re-read in time.
    ///
    /// The runaway this module exists to prevent: past the crossover the buffer
    /// grows faster than it can be read, and the lag comes back worse than it
    /// started.
    #[must_use]
    pub fn should_trim(&self, buffered: Duration) -> bool {
        buffered > self.target_buffer()
    }

    /// Fold one pass's timing into the measured cost.
    ///
    /// A running average rather than the latest reading: identical buffers
    /// differ by about a third depending on how much was said in them, and
    /// trimming on the basis of one unusually fast pass is how a buffer grows
    /// until it cannot be read at all.
    fn measure(&mut self, took: Duration, buffered: Duration) {
        let seconds = buffered.as_secs_f32();
        if seconds < 0.5 {
            return;
        }
        let observed = took.as_secs_f32() / seconds;
        self.cost_per_second = self.cost_per_second.mul_add(0.7, observed * 0.3);

        let pass = took.as_secs_f32();
        self.pass_time = if self.pass_time <= 0.0 {
            pass
        } else {
            self.pass_time.mul_add(0.7, pass * 0.3)
        };
    }

    /// How long a pass typically takes, as measured.
    #[must_use]
    pub fn typical_pass(&self) -> Duration {
        Duration::from_secs_f32(self.pass_time.max(0.0))
    }

    /// When to read the buffer again: the interval, or longer when passes
    /// take longer than their share of it.
    ///
    /// This is what replaced "three slow passes and give up". The buffer is
    /// bounded by [`Progressive::target_buffer`], so a slow machine does not
    /// fall further behind on every phrase — its lag is a pass or two and it
    /// stays there — and the honest response is to re-read at the pace it can
    /// manage and say so, not to stop. A pass that takes longer than
    /// `Streaming::target` of the interval pushes the next one out to
    /// pass-time divided by that fraction; a quick pass brings it back to the
    /// floor.
    #[must_use]
    pub fn next_pass_in(&self) -> Duration {
        let floor = self.rules.interval.as_secs_f32();
        let paced = self.pass_time / self.rules.target.into_inner();
        Duration::from_secs_f32(paced.max(floor))
    }

    /// The pace, when it has had to slow past the interval by half again.
    ///
    /// Worth one sentence to the person, once — the stage's job is to say it
    /// and carry on. `None` while the machine is keeping the floor or near it,
    /// because a pace that wobbles between 500 and 600 ms is not news.
    #[must_use]
    pub fn lagging(&self) -> Option<Duration> {
        let pace = self.next_pass_in();
        let floor = self.rules.interval.as_secs_f32();
        (pace.as_secs_f32() > floor * 1.5).then_some(pace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<&str> {
        text.split_whitespace().collect()
    }

    /// LocalAgreement-2, entire. Two passes have to say the same thing before
    /// a word can be spoken, because a word that is spoken cannot be recalled.
    #[test]
    fn only_what_two_passes_agree_on_is_settled() {
        assert_eq!(
            agreed(&words("the quick brown fox"), &words("the quick brown dog")),
            words("the quick brown")
        );
        assert_eq!(
            agreed(&words("hello"), &words("goodbye")),
            Vec::<&str>::new()
        );
        assert_eq!(
            agreed(&words("the quick"), &words("the quick brown fox")),
            words("the quick"),
            "a longer second pass agrees about the part they share"
        );
    }

    #[test]
    fn a_break_is_the_last_one_not_the_first() {
        assert_eq!(sentence_break(&words("One. Two. Three")), 2);
        assert_eq!(sentence_break(&words("no break here")), 0);
        assert_eq!(clause_break(&words("first, second; third")), 2);
    }

    /// Closing punctuation after a full stop still ends the sentence.
    #[test]
    fn a_quote_after_a_full_stop_still_counts() {
        assert_eq!(
            sentence_break(&words("She said \"stop.\" Then")),
            3,
            "three words: She, said, and the quoted sentence it closes"
        );
    }

    /// The property the whole mode rests on. A word that is handed to the voice
    /// must never be handed to it again.
    #[test]
    fn no_word_is_ever_spoken_twice() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let mut everything = String::new();
        for pass in [
            "The quick",
            "The quick brown fox.",
            "The quick brown fox. It jumped",
            "The quick brown fox. It jumped over.",
            "The quick brown fox. It jumped over.",
        ] {
            let out = session.push(pass, cost, buffered);
            if out.has_speech() {
                if !everything.is_empty() {
                    everything.push(' ');
                }
                everything.push_str(out.speakable());
            }
        }
        everything.push_str(&session.finish());

        let said = words(&everything);
        let mut seen = std::collections::HashMap::new();
        for word in &said {
            *seen.entry(*word).or_insert(0_u32) += 1;
        }
        assert_eq!(
            seen.get("brown").copied().unwrap_or(0),
            1,
            "a word was spoken twice: {everything:?}"
        );
        assert!(everything.contains("quick brown fox"), "{everything:?}");
    }

    /// A word the second pass changed its mind about must not have been spoken.
    #[test]
    fn a_word_that_changed_is_never_spoken() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let first = session.push("I can reproduce it.", cost, buffered);
        assert!(!first.has_speech(), "one pass is not agreement");

        // The recogniser changed its mind about the last two words.
        let second = session.push("I can reduce it.", cost, buffered);
        assert!(
            !second.speakable().contains("reproduce"),
            "it spoke a word that was retracted: {:?}",
            second.speakable()
        );
        assert!(
            second.settled().starts_with("I can"),
            "{:?}",
            second.settled()
        );
    }

    /// Fragments sound like a machine reading a list. A sentence is held until
    /// it can be said whole.
    #[test]
    fn text_is_held_until_it_reaches_a_break() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _first = session.push("hello there", cost, buffered);
        let second = session.push("hello there", cost, buffered);
        assert!(
            !second.has_speech(),
            "two words with no full stop were spoken as a fragment"
        );
        assert_eq!(second.settled(), "hello there", "but they have settled");
    }

    /// ...unless it runs long, in which case a clause break will do. Somebody
    /// who talks for twenty seconds should still hear something come out.
    #[test]
    fn a_long_sentence_breaks_at_a_clause() {
        let rules = Streaming::builder().clause_after(4).build();
        let mut session = Progressive::new(rules);
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let text = "so I was thinking, maybe we could";
        let _first = session.push(text, cost, buffered);
        let second = session.push(text, cost, buffered);
        assert!(second.has_speech(), "nothing came out: {second:?}");
        assert!(second.speakable().ends_with("thinking,"), "{second:?}");
    }

    /// The last words of an utterance are the ones most likely to be held back
    /// waiting for a full stop that never comes.
    #[test]
    fn finishing_releases_what_was_being_held() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _first = session.push("just checking", cost, buffered);
        let _second = session.push("just checking", cost, buffered);
        assert_eq!(session.finish(), "just checking");
        assert_eq!(session.finish(), "", "and not a second time");
    }

    /// Finishing releases the final hypothesis, not only what two passes
    /// agreed on. The last pass ran on the endpoint-confirmed buffer, so its
    /// unstable words are the best knowledge there will ever be — holding
    /// them back for an agreement that can no longer happen is how the last
    /// second of every utterance went missing.
    #[test]
    fn finishing_releases_the_final_hypothesis() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _first = session.push("we should try the other", cost, buffered);
        // "approach" arrives only in the final pass; nothing ever seconds it.
        let _second = session.push("we should try the other approach", cost, buffered);
        assert_eq!(session.finish(), "we should try the other approach");
    }

    /// A final pass that heard nothing must not erase the tail: the settled
    /// words are the fallback when the last hypothesis is empty.
    #[test]
    fn a_silent_final_pass_does_not_erase_the_tail() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _first = session.push("hold the door", cost, buffered);
        let _second = session.push("hold the door", cost, buffered);
        let _third = session.push("", cost, buffered);
        assert_eq!(session.finish(), "hold the door");
    }

    /// After a finish the next stretch starts clean: nothing left over to
    /// skip past, nothing stale to agree with. The forgetting lives inside
    /// `finish` because a caller that released without forgetting re-spoke
    /// the old utterance — that bug shipped, and now it cannot be written.
    #[test]
    fn finishing_leaves_nothing_for_the_next_stretch() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _first = session.push("the first stretch.", cost, buffered);
        let _second = session.push("the first stretch.", cost, buffered);
        let _done = session.finish();

        let _third = session.push("a second stretch.", cost, buffered);
        let fourth = session.push("a second stretch.", cost, buffered);
        assert_eq!(
            fourth.speakable(),
            "a second stretch.",
            "the new stretch, whole, with nothing from the old one"
        );
    }

    /// A pass that rewords something already said aloud must not make finish
    /// repeat it: the spoken count applies to the final hypothesis too.
    #[test]
    fn reworded_early_words_are_not_spoken_again() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _one = session.push("I can see it. and", cost, buffered);
        let two = session.push("I can see it. and now", cost, buffered);
        assert_eq!(two.speakable(), "I can see it.");
        // The final pass rewrites a word that has already been spoken.
        let _three = session.push("I could see it. and now then", cost, buffered);
        assert_eq!(
            session.finish(),
            "and now then",
            "finish must release only what follows the spoken words"
        );
    }

    /// The recogniser re-tokenised words that were already spoken. Finding
    /// the new words by count, past the old tokenisation's length, lost one
    /// — "And" — or said one twice; by letters, the new words are the new
    /// words.
    #[test]
    fn a_retokenised_prefix_neither_drops_nor_repeats_a_word() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _one = session.push("The quick brown fox.", cost, buffered);
        let two = session.push("The quick brown fox.", cost, buffered);
        assert_eq!(two.speakable(), "The quick brown fox.");

        // Four spoken words come back as three, then the sentence goes on.
        let _three = session.push("The quickbrown fox. And so on.", cost, buffered);
        let four = session.push("The quickbrown fox. And so on.", cost, buffered);
        assert_eq!(four.speakable(), "And so on.", "{four:?}");
        assert_eq!(session.finish(), "");
    }

    /// A spoken word re-tokenised into a longer one is not said again as
    /// part of it: the half that was said is the half that counts.
    #[test]
    fn a_word_straddling_what_was_spoken_is_not_said_again() {
        assert_eq!(
            covered(&words("the quick"), &words("the quickbrown fox")),
            Some(2),
            "quickbrown is skipped: quick was said"
        );
        assert_eq!(
            covered(&words("twenty five"), &words("25 is the answer")),
            None,
            "digits are not letters; position is all that is left"
        );
        assert_eq!(covered(&[], &words("anything")), Some(0));
        assert_eq!(
            covered(&words("hold the door"), &words("hold")),
            Some(1),
            "a shorter transcript is covered whole"
        );
    }

    /// The stage cut the buffer at a pause. Whatever was spoken from beyond
    /// the pause will be heard again at the start of the next stretch, and
    /// must not be said again.
    #[test]
    fn words_spoken_past_the_cut_are_not_spoken_again() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _one = session.push("Hello there. How are you?", cost, buffered);
        let two = session.push("Hello there. How are you?", cost, buffered);
        assert_eq!(two.speakable(), "Hello there. How are you?");

        // The pause fell after "there." — the head's own pass hears that.
        let _head = session.push("Hello there.", cost, buffered);
        assert_eq!(
            session.cut(Head::Read),
            "",
            "nothing in the head was unspoken"
        );

        // The tail, re-read from the pause: the spoken sentence comes back.
        let _three = session.push("How are you? Doing today", cost, buffered);
        let four = session.push("How are you? Doing today", cost, buffered);
        assert!(!four.speakable().contains("How are you"), "{four:?}");
        assert_eq!(session.finish(), "Doing today");
    }

    /// And when the head held no words at all, the previous pass still
    /// describes the whole buffer: nothing is released as the head's, and
    /// everything spoken is carried into the tail's stretch.
    #[test]
    fn a_silent_head_releases_nothing_and_carries_everything() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);

        let _one = session.push("Hello there. How are", cost, buffered);
        let two = session.push("Hello there. How are", cost, buffered);
        assert_eq!(two.speakable(), "Hello there.");
        assert_eq!(session.cut(Head::Silent), "");

        let _three = session.push("Hello there. How are you", cost, buffered);
        let four = session.push("Hello there. How are you", cost, buffered);
        assert_eq!(four.settled(), "How are you", "{four:?}");
        assert_eq!(session.finish(), "How are you");
    }

    /// The tail may start mid-sentence: the recogniser opens with the end of
    /// what was carried, not the whole of it.
    #[test]
    fn a_carry_is_matched_by_its_tail() {
        assert_eq!(
            tail_that_opens(&words_owned("How are you?"), &words("are you? Doing")),
            2
        );
        assert_eq!(
            tail_that_opens(&words_owned("How are you?"), &words("Doing today")),
            0,
            "the stretch starts with words nobody has heard"
        );
    }

    fn words_owned(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    /// The finding this module exists for: cost grows with buffer length and
    /// runs away. A slow model has to keep less audio than a fast one.
    #[test]
    fn a_slower_model_keeps_a_shorter_buffer() {
        let rules = Streaming::default();
        let mut quick = Progressive::new(rules);
        let mut slow = Progressive::new(rules);

        for _pass in 0..20_u8 {
            // 35 ms per second of buffer against 200 ms: roughly what 0.7
            // measured between base.en and something much larger.
            let _ignored =
                quick.push("words", Duration::from_millis(350), Duration::from_secs(10));
            let _also = slow.push("words", Duration::from_secs(2), Duration::from_secs(10));
        }

        assert!(
            quick.target_buffer() > slow.target_buffer(),
            "the slow model kept {:?} and the quick one {:?}",
            slow.target_buffer(),
            quick.target_buffer()
        );
        assert!(
            slow.target_buffer() >= rules.keep_tail(),
            "it trimmed into the tail, which is the context it needs"
        );
    }

    /// And the ceiling holds however fast the model looks, so one unusually
    /// quick pass cannot decide to keep a minute of audio.
    #[test]
    fn the_buffer_ceiling_is_never_exceeded() {
        let rules = Streaming::default();
        let mut session = Progressive::new(rules);
        for _pass in 0..50_u8 {
            let _ignored =
                session.push("x", Duration::from_micros(1), Duration::from_secs(10));
        }
        assert!(
            session.target_buffer() <= rules.longest(),
            "{:?}",
            session.target_buffer()
        );
    }

    #[test]
    fn a_long_buffer_is_trimmed_and_a_short_one_is_not() {
        let session = Progressive::new(Streaming::default());
        assert!(!session.should_trim(Duration::from_secs(2)));
        assert!(session.should_trim(Duration::from_mins(2)));
    }

    /// The cut falls at the end of the most recent pause long enough to
    /// count, never inside one that was too short, and it moves with the
    /// pause until speech resumes. Forgetting clears it.
    #[test]
    fn the_cut_is_at_the_end_of_the_last_real_pause() {
        let loud = Probability::try_new(0.9).expect("legal");
        let quiet = Probability::try_new(0.1).expect("legal");
        let threshold = Probability::try_new(0.5).expect("legal");
        // Two windows make a pause.
        let mut pauses = Pauses::new(threshold, crate::endpoint::WINDOW_TIME * 2);
        assert_eq!(pauses.cut_at(), None);

        pauses.saw(loud, 512);
        pauses.saw(quiet, 1024);
        assert_eq!(pauses.cut_at(), None, "one quiet window is not a pause");
        pauses.saw(loud, 1536);
        pauses.saw(quiet, 2048);
        pauses.saw(quiet, 2560);
        assert_eq!(pauses.cut_at(), Some(2560), "two quiet windows are");
        pauses.saw(quiet, 3072);
        assert_eq!(
            pauses.cut_at(),
            Some(3072),
            "and the cut moves with the pause"
        );
        pauses.saw(loud, 3584);
        pauses.saw(loud, 4096);
        assert_eq!(
            pauses.cut_at(),
            Some(3072),
            "speech resuming leaves it where it was"
        );

        pauses.forget();
        assert_eq!(pauses.cut_at(), None);
        pauses.saw(quiet, 512);
        assert_eq!(pauses.cut_at(), None, "the count started afresh");
    }

    /// The prompt for the next pass is what was handed on — spoken words and
    /// the finished tail, never the unstable hypothesis — kept across
    /// stretches and bounded, cut on a character boundary so a multi-byte
    /// word at the edge does not split.
    #[test]
    fn the_context_is_what_was_released_and_stays_bounded() {
        let mut session = Progressive::new(Streaming::default());
        let cost = Duration::from_millis(50);
        let buffered = Duration::from_secs(3);
        assert_eq!(session.context(), "");

        let _first = session.push("Guten Tag. Ich", cost, buffered);
        let out = session.push("Guten Tag. Ich heiße", cost, buffered);
        assert_eq!(out.speakable(), "Guten Tag.");
        assert_eq!(session.context(), "Guten Tag.", "only released words");

        let tail = session.finish();
        assert_eq!(tail, "Ich heiße");
        assert_eq!(session.context(), "Guten Tag. Ich heiße", "finish keeps it");

        for _stretch in 0_u32..40 {
            let _opening = session.push("Übermäßig lange Sätze.", cost, buffered);
            let _second = session.push("Übermäßig lange Sätze.", cost, buffered);
            let _tail = session.finish();
        }
        let kept = session.context();
        assert!(
            kept.chars().count() <= CONTEXT_CHARS,
            "{} chars",
            kept.chars().count()
        );
        assert!(kept.ends_with("Übermäßig lange Sätze."), "{kept}");
        assert!(!kept.starts_with(' '), "{kept:?}");
    }

    /// A machine whose passes do not fit re-reads less often and says so,
    /// rather than being declared unable: degrade, never collapse. The pace
    /// is the pass time over the target fraction, and it is "lagging" once
    /// it has left the floor by half again.
    #[test]
    fn a_slow_machine_paces_itself_and_says_so() {
        let rules = Streaming::builder()
            .interval(Duration::from_millis(500))
            .target(Share::try_new(0.5).expect("a legal share"))
            .build();
        let mut session = Progressive::new(rules);
        assert_eq!(session.next_pass_in(), Duration::from_millis(500));
        assert!(
            session.lagging().is_none(),
            "nothing measured, nothing to say"
        );

        let _slow = session.push("x", Duration::from_secs(2), Duration::from_secs(10));
        assert_eq!(session.typical_pass(), Duration::from_secs(2));
        assert_eq!(
            session.next_pass_in(),
            Duration::from_secs(4),
            "2 s over 0.5"
        );
        assert_eq!(session.lagging(), Some(Duration::from_secs(4)));
    }

    /// And a machine that keeps up reads at the floor, with nothing to say.
    /// A slow moment is smoothed away rather than remembered for ever.
    #[test]
    fn a_fast_machine_reads_at_the_floor() {
        let rules = Streaming::builder()
            .interval(Duration::from_millis(500))
            .build();
        let mut session = Progressive::new(rules);
        let _slow = session.push("x", Duration::from_secs(2), Duration::from_secs(10));
        for _quick in 0_u32..20 {
            let _ignored =
                session.push("x", Duration::from_millis(50), Duration::from_secs(10));
        }
        assert_eq!(session.next_pass_in(), Duration::from_millis(500));
        assert!(
            session.lagging().is_none(),
            "one bad moment became a verdict"
        );
    }

    /// Finishing forgets the words and keeps the measurement: the cost is a
    /// property of the model and the machine, not of one utterance.
    #[test]
    fn finishing_keeps_what_was_measured() {
        let mut session = Progressive::new(Streaming::default());
        for _pass in 0..10_u8 {
            let _ignored =
                session.push("a b c", Duration::from_secs(1), Duration::from_secs(10));
        }
        let measured = session.cost_per_second();
        let _last = session.finish();
        assert!(session.held().is_empty());
        assert!(
            (session.cost_per_second() - measured).abs() < f32::EPSILON,
            "the measurement was thrown away"
        );
    }
}
