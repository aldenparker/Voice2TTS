//! Reading the clipboard, and saying which kind of nothing came back.
//!
//! # An empty clipboard and a busy one are different
//!
//! 0.7 returned `""` for both, so "there is nothing to say" and "another
//! program is holding the clipboard open, try again" produced the same silence.
//! On Windows the second one happens routinely — a spreadsheet or a remote
//! desktop client can hold it for a second at a time — and the app simply did
//! nothing, with no way for anybody to tell which it was.

// The crate-level lints are relaxed for the generated Slint module alone --
// see this crate's Cargo.toml. Hand-written code holds the workspace line.
#![warn(clippy::pedantic, clippy::nursery)]

/// What was on the clipboard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Copied {
    /// Text, ready to say.
    Text(String),
    /// The clipboard is empty, or holds something that is not text.
    Nothing,
    /// Another program is holding it, or this desktop has none.
    ///
    /// Worth a different message: waiting a moment and trying again usually
    /// works, which is not true of an empty clipboard.
    Unavailable(String),
}

impl Copied {
    /// A sentence for the window.
    pub(crate) fn describe(&self) -> String {
        match *self {
            Self::Text(ref text) => text.clone(),
            Self::Nothing => "There is no text on the clipboard.".to_owned(),
            Self::Unavailable(ref why) => {
                format!(
                    "The clipboard could not be read ({why}). Another program may be holding it — try again."
                )
            }
        }
    }
}

/// Read the clipboard.
///
/// A fresh handle each time rather than one held for the life of the app: on
/// Windows an open clipboard handle is a lock other programs trip over, and
/// holding one for hours to save a millisecond is a poor trade.
pub fn read() -> Copied {
    let mut board = match arboard::Clipboard::new() {
        Ok(board) => board,
        Err(why) => return Copied::Unavailable(why.to_string()),
    };
    match board.get_text() {
        Ok(text) if text.trim().is_empty() => Copied::Nothing,
        Ok(text) => Copied::Text(text),
        // `arboard` reports "the clipboard holds no text" and "somebody else
        // has it" through the same type. The one that can be retried is worth
        // separating, and its message is the only thing that says which.
        Err(arboard::Error::ContentNotAvailable) => Copied::Nothing,
        Err(why) => Copied::Unavailable(why.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 0.7 bug: an empty clipboard and a busy one produced the same
    /// silence, and only one of the two is worth trying again.
    #[test]
    fn an_empty_clipboard_does_not_read_like_a_busy_one() {
        let empty = Copied::Nothing;
        let busy = Copied::Unavailable("in use".to_owned());
        assert_ne!(empty.describe(), busy.describe());
        assert!(busy.describe().contains("try again"), "{}", busy.describe());
        assert!(
            !empty.describe().contains("try again"),
            "{}",
            empty.describe()
        );
    }

    #[test]
    fn text_describes_as_itself() {
        assert_eq!(Copied::Text("hello".to_owned()).describe(), "hello");
    }
}
