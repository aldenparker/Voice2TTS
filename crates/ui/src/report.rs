//! Turning a bug report into a GitHub issue somebody only has to submit.
//!
//! The report itself is composed by the shell, which is the only thing that
//! knows the plan, the advice and the settings. What lives here is the last
//! yard: the address of the issue form, and the rule for how much of the
//! report can ride in the URL.
//!
//! # Why the clipboard carries it too
//!
//! A URL is the one way to open the form pre-filled without an account token,
//! and it has a length past which GitHub answers with an error page instead
//! of a form. A report that fits goes in the URL *and* on the clipboard; one
//! that does not goes on the clipboard with a one-line URL asking for a paste.
//! Either way the person is never left with a blank form and a file to find.

// The crate-level lints are relaxed for the generated Slint module alone --
// see this crate's Cargo.toml. Hand-written code holds the workspace line.
#![warn(clippy::pedantic, clippy::nursery, clippy::wildcard_enum_match_arm)]
#![cfg_attr(
    not(test),
    warn(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};

/// The issue form, from the manifest so a fork reports to itself.
pub const ISSUES: &str = concat!(env!("CARGO_PKG_REPOSITORY"), "/issues/new");

/// The longest URL worth handing a browser.
///
/// GitHub stops serving the form somewhere past eight kilobytes, and browsers
/// and launchers have their own, lower, opinions; seven thousand is under all
/// of the ones measured with room for the title.
const LONGEST_URL: usize = 7_000;

/// What the body says when the report itself would not fit in the URL.
pub const PASTE_INSTEAD: &str = "The report is on your clipboard — paste it here (Ctrl+V), then describe what you were doing.";

/// The URL that opens a new issue with this title and, when it fits, this
/// report as the body.
pub fn issue_url(title: &str, report: &str) -> String {
    let with_report = address(title, report);
    if with_report.len() <= LONGEST_URL {
        return with_report;
    }
    address(title, PASTE_INSTEAD)
}

/// Whether the report rode in the URL, for the sentence the window says.
pub fn carries_the_report(url: &str) -> bool {
    !url.contains(&encoded(PASTE_INSTEAD))
}

fn address(title: &str, body: &str) -> String {
    format!("{ISSUES}?title={}&body={}", encoded(title), encoded(body))
}

/// Percent-encode for a query string: everything but letters and digits.
///
/// Broader than the RFC requires, and deliberately: `+`, `&` and `#` in a
/// report would otherwise split the query or become spaces, and a report
/// that arrives with its own punctuation mangled is one nobody can read.
fn encoded(text: &str) -> String {
    utf8_percent_encode(text, NON_ALPHANUMERIC).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The form is this project's own, and the report rides along when it
    /// is short enough — punctuation included, not split into a second
    /// query parameter.
    #[test]
    fn a_short_report_rides_in_the_url() {
        let url = issue_url("Bug: it stopped", "threads: 8\nvoices & models: 2 + 3 #1");
        assert!(url.starts_with(ISSUES), "{url}");
        assert!(url.contains("title=Bug%3A%20it%20stopped"), "{url}");
        assert!(
            url.contains("%26%20models%3A%202%20%2B%203%20%231"),
            "{url}"
        );
        assert!(carries_the_report(&url));
    }

    /// A report too long for a URL is not truncated into nonsense: the URL
    /// asks for a paste, and the caller knows to say so.
    #[test]
    fn a_long_report_asks_for_a_paste_instead() {
        let long = "line\n".repeat(5_000);
        let url = issue_url("Bug", &long);
        assert!(url.len() <= LONGEST_URL, "{} bytes", url.len());
        assert!(!carries_the_report(&url));
        assert!(url.contains("clipboard"), "{url}");
    }

    /// Non-ASCII — a Japanese model name, a typographic dash in the
    /// advice — survives the trip as UTF-8 rather than a question mark.
    #[test]
    fn unicode_is_encoded_not_dropped() {
        let url = issue_url("Bug", "voice: ja_JP — 日本語");
        assert!(url.contains("%E2%80%94"), "{url}");
        assert!(url.contains("%E6%97%A5"), "{url}");
    }
}
