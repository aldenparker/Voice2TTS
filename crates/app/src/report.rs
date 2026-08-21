//! Writing to standard output, without the macro that is banned everywhere.
//!
//! `println!` is disallowed workspace-wide, and the reason is real: a windowed
//! Windows build has no console attached, so a message written that way is not
//! quiet — it is gone. Every *diagnostic* therefore goes through `tracing`.
//!
//! But a command-line tool's **result** is not a diagnostic. `voice2tts
//! transcribe foo.wav` exists to put a transcript on standard output where a
//! shell can redirect it, and that has to be stdout rather than a log line.
//!
//! So: one module, writing bytes rather than invoking a macro. The ban stays
//! intact, and the two kinds of output stay visibly different in the source —
//! `report::line` is a result, `tracing::info!` is a remark about how the
//! result was arrived at.

use std::io::Write as _;

/// Write one line to standard output.
///
/// A closed pipe is ignored rather than reported. `voice2tts voices | head -3`
/// closes stdout on purpose, and the tool has nothing useful to say about that.
pub(crate) fn line(text: &str) {
    let mut out = std::io::stdout().lock();
    let _text = out.write_all(text.as_bytes());
    let _newline = out.write_all(b"\n");
    let _flushed = out.flush();
}

/// Write a line to standard error.
///
/// For the one message that is neither a log line nor a result: the reason the
/// program is about to exit non-zero. It goes to stderr so that piping the
/// output of a failed run does not silently produce an empty file.
pub(crate) fn problem(text: &str) {
    let mut err = std::io::stderr().lock();
    let _text = err.write_all(text.as_bytes());
    let _newline = err.write_all(b"\n");
    let _flushed = err.flush();
}
