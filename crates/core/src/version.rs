//! A version, as a number that can be compared rather than a string.
//!
//! # Why not just compare the strings
//!
//! Because `"0.10.0" < "0.9.0"` is true of strings and false of versions, and
//! an updater that believes it will offer people a downgrade — or, worse, will
//! stop offering them anything the day the minor number reaches ten. That is
//! not a hypothetical class of bug; it is the single most common one in
//! hand-written update checks.
//!
//! # What it deliberately does not do
//!
//! Pre-release tags, build metadata, and the rest of the semantic-versioning
//! grammar. This project ships `0.8.0` and `0.8.1`; a `-beta.2` would be a
//! decision to make on the day, not a parser to carry until then. A version
//! this build cannot read is refused with a message rather than guessed at.

use std::fmt;

/// A released version: three numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub struct Version {
    // Field order IS the comparison order: `derive(Ord)` compares
    // lexicographically by declaration, which is exactly what a version wants.
    // Reordering these silently changes what "newer" means.
    major: u32,
    minor: u32,
    patch: u32,
}

/// Why a version could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{found:?} is not a version this build understands (expected 1.2.3)")]
#[non_exhaustive]
pub struct NotAVersion {
    /// What was offered.
    found: String,
}

impl NotAVersion {
    /// What was offered, quoted back.
    #[must_use]
    pub fn found(&self) -> &str {
        &self.found
    }
}

impl Version {
    /// A version.
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// The version of whatever is running.
    ///
    /// Read from Cargo at compile time, so it cannot drift from the binary it
    /// describes — which a constant typed out here certainly would.
    ///
    /// # Errors
    ///
    /// [`NotAVersion`] if the package version ever stops being three numbers.
    /// A `Result` rather than a panic because this project does not panic, and
    /// because the answer is genuinely useful: the updater says it cannot tell
    /// what it is, which is better than a crash on startup.
    pub fn running() -> Result<Self, NotAVersion> {
        Self::parse(env!("CARGO_PKG_VERSION"))
    }

    /// Read `1.2.3`, with or without a leading `v`.
    ///
    /// The `v` is forgiven because that is how the tags are written and how
    /// every release page spells them, and refusing it would be pedantry with
    /// a bug in it.
    ///
    /// # Errors
    ///
    /// [`NotAVersion`] naming what was offered. Never a silent zero: a version
    /// that could not be read and became `0.0.0` would make every release look
    /// newer than everything.
    pub fn parse(text: &str) -> Result<Self, NotAVersion> {
        let refused = || NotAVersion {
            found: text.trim().to_owned(),
        };
        let trimmed = text.trim().trim_start_matches(['v', 'V']);
        let mut parts = trimmed.split('.');
        let mut number = || {
            parts
                .next()
                .ok_or_else(refused)?
                .parse::<u32>()
                .map_err(|_ignored| refused())
        };
        let major = number()?;
        let minor = number()?;
        let patch = number()?;
        if parts.next().is_some() {
            return Err(refused());
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// The first number.
    #[must_use]
    pub const fn major(self) -> u32 {
        self.major
    }

    /// The second.
    #[must_use]
    pub const fn minor(self) -> u32 {
        self.minor
    }

    /// The third.
    #[must_use]
    pub const fn patch(self) -> u32 {
        self.patch
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bug this type exists to prevent. As strings, `"0.10.0"` sorts
    /// *before* `"0.9.0"`, so a string comparison stops offering updates the
    /// day the minor number reaches ten.
    #[test]
    fn ten_is_newer_than_nine() {
        let nine = Version::parse("0.9.0").expect("a version");
        let ten = Version::parse("0.10.0").expect("a version");
        assert!(ten > nine, "{ten} should be newer than {nine}");
        assert!("0.10.0" < "0.9.0", "and this is why it cannot be a string");
    }

    #[test]
    fn the_numbers_are_compared_in_the_right_order() {
        let ordered = [
            Version::new(0, 8, 0),
            Version::new(0, 8, 1),
            Version::new(0, 9, 0),
            Version::new(0, 10, 0),
            Version::new(1, 0, 0),
            Version::new(1, 0, 1),
        ];
        for pair in ordered.windows(2) {
            let (Some(before), Some(after)) = (pair.first(), pair.get(1)) else {
                continue;
            };
            assert!(after > before, "{after} should be newer than {before}");
        }
    }

    /// Tags are written with a `v` and release pages show them that way.
    #[test]
    fn a_leading_v_is_forgiven() {
        assert_eq!(
            Version::parse("v0.8.0").expect("a version"),
            Version::new(0, 8, 0)
        );
        assert_eq!(
            Version::parse("  V1.2.3  ").expect("a version"),
            Version::new(1, 2, 3)
        );
    }

    /// A version that cannot be read must never become `0.0.0`: everything
    /// would then look newer than it, and the updater would offer a downgrade
    /// to anybody it could not parse.
    #[test]
    fn nonsense_is_refused_rather_than_zeroed() {
        for offered in ["", "next", "0.8", "0.8.0.1", "0.8.x", "0.8.0-beta.1"] {
            let refused = Version::parse(offered);
            assert!(refused.is_err(), "{offered:?} parsed as {refused:?}");
        }
    }

    /// The message has to quote what it was given, or a bug report about it
    /// contains nothing anybody can act on.
    #[test]
    fn the_refusal_says_what_it_was_given() {
        let refused = Version::parse("tuesday").expect_err("not a version");
        assert_eq!(refused.found(), "tuesday");
        assert!(refused.to_string().contains("tuesday"), "{refused}");
    }

    /// The running version comes from Cargo, so it cannot drift from the
    /// binary. If this ever fails, the package version stopped being three
    /// numbers and the updater needs to know before a user does.
    #[test]
    fn the_running_version_reads() {
        let running = Version::running().expect("the package version is three numbers");
        assert_eq!(running.to_string(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn it_reads_back_what_it_writes() {
        for version in [
            Version::new(0, 0, 0),
            Version::new(0, 8, 0),
            Version::new(12, 34, 56),
        ] {
            let written = version.to_string();
            assert_eq!(Version::parse(&written).expect(&written), version);
        }
    }
}
