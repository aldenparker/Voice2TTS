//! Cutting a recogniser's runaway short.
//!
//! # What a runaway is
//!
//! Whisper's decoder stops when it produces end-of-text, and it produces that
//! when the audio it is attending to has plainly ended. Fed something it cannot
//! make sense of — an echo of the app's own voice, a tail of noise, speech cut
//! mid-word — it sometimes never does, and instead repeats its last word or
//! phrase until the length cap: `five five five five five…`, hundreds of
//! times. That is not a mishearing; nobody said anything hundreds of times.
//! Spoken aloud, it is a minute of the voice saying one word, and the person
//! who said it once sits through the lot.
//!
//! # Two defences, and this is the second
//!
//! The first is a length cap proportional to the audio — nobody says more
//! words per second than a budget allows — and it lives beside the decoder in
//! `voice2tts_models::whisper`. This is the second: whatever the decoder
//! returns, a tail made of one unit repeated over and over is cut to a single
//! copy. A *unit* is a word where the text has spaces and a character where
//! it does not, because Japanese repeats the same way and has no spaces to
//! split on.
//!
//! The rule is deliberately narrow: the repeated tail must run to the very
//! end, be at least [`REPEATS_TO_CUT`] copies long, and the repeating unit at
//! most [`LONGEST_UNIT`] items — "no, no, no, I said no" is not a runaway and
//! is left alone; three hundred `no`s are.

/// How many consecutive copies of a phrase at the end mean the decoder ran
/// away rather than the person repeating themselves.
///
/// Four. People say a word twice for emphasis and three times in a hurry;
/// four identical copies ending the transcript is the decoder.
pub const REPEATS_TO_CUT: usize = 4;

/// The longest repeating unit looked for, in words or characters.
///
/// A runaway repeats a word or a short phrase; twelve units is a whole short
/// sentence, and past that a match would be a person reciting, not a decoder
/// stuck.
pub const LONGEST_UNIT: usize = 12;

/// What cutting found.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Cut {
    /// The text with the runaway tail reduced to one copy.
    text: String,
    /// How many copies were removed. Zero means the text was left alone.
    removed: usize,
}

impl Cut {
    /// The text, with any runaway tail reduced to one copy.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The text, owned.
    #[must_use]
    pub fn into_text(self) -> String {
        self.text
    }

    /// How many copies were removed; zero when the text was left alone.
    #[must_use]
    pub const fn removed(&self) -> usize {
        self.removed
    }
}

/// Cut a runaway tail down to a single copy of the repeated unit.
///
/// Returns the text unchanged, with `removed == 0`, when there is no runaway.
/// The text before the tail is never touched — a transcript that happens to
/// repeat a word in its middle is somebody's sentence.
#[must_use]
pub fn cut(text: &str) -> Cut {
    let has_spaces = text.contains(char::is_whitespace);
    let units: Vec<String> = if has_spaces {
        text.split_whitespace().map(str::to_owned).collect()
    } else {
        text.chars().map(String::from).collect()
    };
    let Some((period, copies)) = repeating_tail(&units) else {
        return Cut {
            text: text.to_owned(),
            removed: 0,
        };
    };
    let keep = units
        .len()
        .saturating_sub(period.saturating_mul(copies - 1));
    let mut kept: Vec<String> = units.get(..keep).unwrap_or(&units).to_vec();
    // The full stop the decoder finally put on the last copy belongs on
    // the one copy that is kept.
    if let (Some(last_unit), Some(kept_last)) = (units.last(), kept.last_mut())
        && let Some(stop) = last_unit
            .chars()
            .next_back()
            .filter(|c| TERMINAL.contains(c))
        && !kept_last.ends_with(stop)
    {
        kept_last.push(stop);
    }
    let joined = if has_spaces {
        kept.join(" ")
    } else {
        kept.concat()
    };
    Cut {
        text: joined,
        removed: copies - 1,
    }
}

/// The punctuation a repeated unit may end on without being a different unit.
///
/// A decoder that finally reaches end-of-text puts a full stop on the last
/// copy: `five five five five.` is four copies of `five`, not three and a
/// stranger. Compared without it, kept with it.
const TERMINAL: &[char] = &['.', ',', '!', '?', ';', ':', '。', '、', '！', '？'];

/// Whether two runs of units are the same run, terminal punctuation aside.
fn same_units(a: &[String], b: &[String]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.trim_end_matches(TERMINAL) == y.trim_end_matches(TERMINAL))
}

/// The shortest unit that repeats to the end at least [`REPEATS_TO_CUT`]
/// times, as `(period, copies)`.
///
/// Shortest first, so `a a a a a a` is one unit six times rather than two
/// units three times, and the cut leaves one `a`.
fn repeating_tail(units: &[String]) -> Option<(usize, usize)> {
    for period in 1..=LONGEST_UNIT {
        if period.saturating_mul(REPEATS_TO_CUT) > units.len() {
            break;
        }
        let mut copies = 1;
        loop {
            let this_start = units
                .len()
                .saturating_sub(period.saturating_mul(copies + 1));
            let last_start = units.len().saturating_sub(period);
            let (Some(this), Some(last)) = (
                units.get(this_start..this_start.saturating_add(period)),
                units.get(last_start..),
            ) else {
                break;
            };
            if period.saturating_mul(copies + 1) > units.len() || !same_units(this, last) {
                break;
            }
            copies += 1;
        }
        if copies >= REPEATS_TO_CUT {
            return Some((period, copies));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The failure this exists for: one word, hundreds of times.
    #[test]
    fn a_word_repeated_to_the_end_is_cut_to_one() {
        let runaway = format!("the quick brown fox {}", "five ".repeat(300).trim_end());
        let trimmed = cut(&runaway);
        assert_eq!(trimmed.text(), "the quick brown fox five");
        assert_eq!(trimmed.removed(), 299);
    }

    /// The decoder found end-of-text at last and put a full stop on the final
    /// copy. That is still a runaway, and the stop stays on the copy kept.
    #[test]
    fn a_full_stop_on_the_last_copy_does_not_hide_a_runaway() {
        let runaway = format!("the fox {}five.", "five ".repeat(299));
        let trimmed = cut(&runaway);
        assert_eq!(trimmed.text(), "the fox five.");
        assert_eq!(trimmed.removed(), 299);
    }

    /// A phrase repeats the same way, and the shortest period wins.
    #[test]
    fn a_repeated_phrase_is_cut_to_one_copy() {
        let trimmed = cut(
            "I said with five boxing wits with five boxing wits with five boxing wits with five boxing wits",
        );
        assert_eq!(trimmed.text(), "I said with five boxing wits");
        assert_eq!(trimmed.removed(), 3);
    }

    /// Japanese has no spaces; the unit is a character or a run of them.
    #[test]
    fn text_without_spaces_repeats_by_character() {
        let by_character = cut("こんにちはだだだだだだだだ");
        assert_eq!(by_character.text(), "こんにちはだ");
        assert_eq!(by_character.removed(), 7);
        let by_phrase = cut(&"ありがとう".repeat(5));
        assert_eq!(by_phrase.text(), "ありがとう");
        assert_eq!(by_phrase.removed(), 4);
    }

    /// People repeat themselves. Three copies is emphasis and stays; a
    /// repeat in the middle of a sentence is a sentence.
    #[test]
    fn a_person_repeating_themselves_is_left_alone() {
        for said in [
            "no no no I said no",
            "no, no, no.",
            "it was very very very good",
            "the the the the end of it was fine",
        ] {
            let kept = cut(said);
            assert_eq!(kept.text(), said, "{said:?} was cut");
            assert_eq!(kept.removed(), 0);
        }
    }

    /// Empty and one-word transcripts pass through untouched.
    #[test]
    fn short_text_passes_through() {
        assert_eq!(cut("").removed(), 0);
        assert_eq!(cut("hello").text(), "hello");
        assert_eq!(cut("a a a").removed(), 0, "three is not four");
        assert_eq!(cut("a a a a").removed(), 3, "four is");
    }
}
