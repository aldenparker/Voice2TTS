//! Cutting text into sentences.
//!
//! # Why this is needed at all
//!
//! Marian translation models are **sentence-level**. Handed two sentences they
//! translate the first and stop, and the result is a perfectly fluent sentence
//! that is missing half of what somebody said — with nothing anywhere reporting
//! a problem, because from the model's side nothing went wrong.
//!
//! Found by running it: "Hello, can you hear me? This is a test of the
//! translation." came back as "Hallo, können Sie mich hören?" and the second
//! sentence was simply gone.
//!
//! 0.7 never hit this because it fed the translator one utterance at a time and
//! its own note says "this pipeline already works one utterance at a time" — but
//! an utterance is however much somebody says before they pause, and people say
//! two sentences in a breath all the time.
//!
//! # What counts as a sentence
//!
//! A run ending in `.`, `!`, `?`, or their full-width equivalents, plus any
//! closing quotes or brackets that follow. Deliberately simple: this is speech
//! somebody just said, not a legal document, and a splitter clever enough to
//! know that "Dr." is not a sentence end is a splitter clever enough to be
//! wrong in ways nobody can predict.
//!
//! Text with no terminator at all is one sentence, which is the common case for
//! a short utterance.

/// Terminators that need a space after them to count.
///
/// The ambiguous ones. A full stop is a sentence end, a decimal point and an
/// abbreviation's dot — and the only cheap way to tell is what follows.
const AMBIGUOUS: [char; 3] = ['.', '!', '?'];

/// Terminators that end a sentence on their own.
///
/// The full-width forms Japanese and Chinese use. They are unambiguous — they
/// are *only* sentence ends — and they are not followed by a space, so a rule
/// that required one would return an entire Japanese utterance as one sentence.
const DEFINITE: [char; 3] = ['。', '！', '？'];

/// Characters that may follow a terminator and still belong to the sentence.
const TRAILING: [char; 8] = ['"', '\'', ')', ']', '»', '”', '’', '」'];

/// Cut text into sentences.
///
/// Never returns an empty slice for non-empty input: text with no terminator is
/// one sentence, which is what a short utterance usually is.
#[must_use]
pub fn split(text: &str) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let symbols: Vec<(usize, char)> = trimmed.char_indices().collect();
    let mut sentences = Vec::new();
    let mut start = 0_usize;
    let mut at = 0_usize;

    while at < symbols.len() {
        let Some(&(_, symbol)) = symbols.get(at) else {
            break;
        };
        let definite = DEFINITE.contains(&symbol);
        if !definite && !AMBIGUOUS.contains(&symbol) {
            at = at.saturating_add(1);
            continue;
        }

        // Take the whole run — "What?!" is one ending, not two — and then any
        // closing punctuation, which belongs to the sentence it closes.
        let mut end = at.saturating_add(1);
        while symbols
            .get(end)
            .is_some_and(|&(_, next)| DEFINITE.contains(&next) || AMBIGUOUS.contains(&next))
        {
            end = end.saturating_add(1);
        }
        while symbols
            .get(end)
            .is_some_and(|&(_, next)| TRAILING.contains(&next))
        {
            end = end.saturating_add(1);
        }

        let cuts = match symbols.get(end) {
            // End of the text: whatever this is, it is the last sentence.
            None => true,
            // A full-width terminator is only ever a sentence end.
            Some(_) if definite => true,
            // An ASCII one needs a space after it — `3.14` is one word — and
            // the next word must not start lowercase, or `e.g. this one`
            // becomes two sentences.
            Some(&(_, next)) => next.is_whitespace() && starts_a_sentence(&symbols, end),
        };

        if cuts {
            let cut = symbols.get(end).map_or(trimmed.len(), |&(byte, _)| byte);
            let piece = trimmed.get(start..cut).unwrap_or("").trim();
            if !piece.is_empty() {
                sentences.push(piece);
            }
            start = cut;
        }
        at = end;
    }

    let last = trimmed.get(start..).unwrap_or("").trim();
    if !last.is_empty() {
        sentences.push(last);
    }
    if sentences.is_empty() {
        sentences.push(trimmed);
    }
    sentences
}

/// Whether what follows position `from` looks like the start of a sentence.
///
/// Anything but a lowercase letter. That is a heuristic and it is a deliberate
/// one: a splitter clever enough to know that "Dr." is not a sentence end is a
/// splitter clever enough to be wrong in ways nobody can predict, and the cost
/// of being wrong here is one extra call to a translation model.
fn starts_a_sentence(symbols: &[(usize, char)], from: usize) -> bool {
    symbols
        .iter()
        .skip(from)
        .find(|&&(_, symbol)| !symbol.is_whitespace())
        .is_none_or(|&(_, symbol)| !symbol.is_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bug this module exists for. Two sentences into a Marian model
    /// produced one translated sentence and silence where the other should be.
    #[test]
    fn two_sentences_are_two_sentences() {
        assert_eq!(
            split("Hello, can you hear me? This is a test of the translation."),
            vec![
                "Hello, can you hear me?",
                "This is a test of the translation."
            ]
        );
    }

    /// The common case: somebody says a few words and stops.
    #[test]
    fn text_with_no_terminator_is_one_sentence() {
        assert_eq!(split("be right back"), vec!["be right back"]);
    }

    #[test]
    fn nothing_splits_into_nothing() {
        assert!(split("").is_empty());
        assert!(split("   ").is_empty());
    }

    /// A number is not two sentences, and neither is an abbreviation written
    /// without a space after it.
    #[test]
    fn a_dot_inside_a_word_does_not_end_a_sentence() {
        assert_eq!(split("It is 3.14 exactly."), vec!["It is 3.14 exactly."]);
        assert_eq!(split("e.g. this one"), vec!["e.g. this one"]);
    }

    /// A quotation mark after a full stop belongs to the sentence it closes,
    /// not to the next one.
    #[test]
    fn closing_punctuation_stays_with_its_sentence() {
        assert_eq!(
            split("She said \"stop.\" Then she left."),
            vec!["She said \"stop.\"", "Then she left."]
        );
    }

    /// Japanese ends sentences with a different character, and an utterance
    /// without this would arrive at the translator as one enormous sentence.
    #[test]
    fn japanese_sentence_endings_count() {
        let cut = split("こんにちは。元気ですか。");
        assert_eq!(cut.len(), 2, "{cut:?}");
    }

    /// Several terminators in a row are one ending, not three empty sentences.
    #[test]
    fn a_run_of_terminators_is_one_ending() {
        assert_eq!(split("What?! Really..."), vec!["What?!", "Really..."]);
    }

    /// Every piece has to be non-empty and trimmed, or a translator is handed
    /// an empty string and reports that it produced nothing.
    #[test]
    fn no_piece_is_empty_or_padded() {
        for text in [
            "One.  Two.   Three.",
            "  leading and trailing  ",
            "A? B! C.",
        ] {
            for piece in split(text) {
                assert!(!piece.is_empty(), "{text:?}");
                assert_eq!(piece, piece.trim(), "{text:?}");
            }
        }
    }

    /// Nothing is lost. Whatever comes out, put back together, is what went in
    /// apart from the whitespace between sentences.
    #[test]
    fn splitting_loses_no_words() {
        let text = "Hello, can you hear me? This is a test. And a third one!";
        let rejoined = split(text).join(" ");
        assert_eq!(rejoined, text);
    }
}
