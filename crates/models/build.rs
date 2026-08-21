//! Two things the engine crates need and do not arrange for themselves.
//!
//! 1. **`advapi32`.** espeak-ng reads the registry to find its data directory on
//!    Windows, and `espeak-rs-sys` never declares the import library that
//!    provides `RegOpenKeyExA`. Without it the link fails with two unresolved
//!    externals whose names mention neither espeak nor a data directory.
//!
//! 2. **`espeak-ng-data`.** espeak-ng is *compiled in*, but its pronunciation
//!    dictionaries are 12 MB of data files it opens at runtime, and it finds
//!    them by looking beside the executable. `espeak-rs-sys` builds them and
//!    leaves them in its own `OUT_DIR`, where nothing will ever look.
//!
//!    Copying them beside the binary here is not a test convenience — it is
//!    exactly what the installer has to do, done at the one moment we know
//!    where both ends are. Skipping it produces `Failed to set voice: en-us`,
//!    which reads like a missing language and is a missing directory.

use std::fs;
use std::path::{Path, PathBuf};

/// Cargo reads build-script directives from stdout. There is no other channel,
/// so the workspace ban on `println!` -- which is about a windowed binary
/// having no console -- does not apply in this file.
macro_rules! directive {
    ($($arg:tt)*) => {
        #[expect(
            clippy::disallowed_macros,
            reason = "cargo reads build script directives from stdout; there is no other channel"
        )]
        {
            println!($($arg)*);
        }
    };
}

fn main() {
    directive!("cargo:rerun-if-changed=build.rs");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        directive!("cargo:rustc-link-lib=advapi32");
    }

    match (espeak_data(), profile_dir()) {
        (Some(dictionaries), Some(profile)) => {
            // Beside the binary for `cargo run`, and beside the test binaries
            // for `cargo test`. espeak looks in the directory of the running
            // executable, and those are two different directories.
            for beside in [profile.clone(), profile.join("deps")] {
                if beside.is_dir() {
                    copy_tree(&dictionaries, &beside.join("espeak-ng-data"));
                }
            }
        }
        (dictionaries, profile) => {
            // A warning rather than a failure: the library still links, and a
            // packaging job that stages the data another way is legitimate.
            // What is not acceptable is finding out at the first utterance.
            directive!(
                "cargo:warning=espeak-ng-data was not staged (dictionaries={dictionaries:?}, profile={profile:?}); \
                 synthesis will fail with \"Failed to set voice\" until it is beside the binary"
            );
        }
    }
}

/// Where `espeak-rs-sys` left the built dictionaries.
///
/// Our own `OUT_DIR` is `<target>/<profile>/build/<us>-<hash>/out`, so its
/// grandparent is the directory holding every build script's output, including
/// the one we want. `espeak-rs-sys` has no `links` key, so there is no
/// `DEP_*` variable to ask instead.
///
/// # Two directories, one of them a trap
///
/// The build leaves `espeak-ng-data` in three places. `out/share/` looks like
/// the installed one and is **missing `lang/`** — the directory holding every
/// language voice. Staging that copy gets espeak far enough to enumerate its
/// 350 variant voices and print warnings about them, and then fail with
/// `Failed to set voice: en-us`, which is a message about the one thing that
/// is not wrong.
///
/// So the test is not "does this directory exist" but "does it have `lang/`" —
/// proved, not present, in a build script.
fn espeak_data() -> Option<PathBuf> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    let builds = out.parent()?.parent()?;
    let roots: Vec<PathBuf> = fs::read_dir(builds)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("espeak-rs-sys-"))
        })
        .collect();

    let mut complete: Vec<PathBuf> = roots
        .iter()
        .flat_map(|root| {
            [
                root.join("out").join("build").join("espeak-ng-data"),
                root.join("out").join("espeak-ng").join("espeak-ng-data"),
                root.join("out").join("share").join("espeak-ng-data"),
            ]
        })
        .filter(|path| path.join("lang").is_dir() && path.join("voices").is_dir())
        .collect();
    complete.sort();
    complete.pop()
}

/// `<target>/<profile>`, where the binaries end up.
fn profile_dir() -> Option<PathBuf> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    // .../<profile>/build/<crate>-<hash>/out
    Some(out.parent()?.parent()?.parent()?.to_path_buf())
}

/// Copy a directory tree, skipping files that are already there.
///
/// Not a general-purpose copy: espeak's data is a flat-ish tree of small files
/// that never change between builds, so "already there" is the common case and
/// re-copying twelve megabytes on every `cargo test` is not.
fn copy_tree(from: &Path, to: &Path) {
    let Ok(entries) = fs::read_dir(from) else {
        return;
    };
    if fs::create_dir_all(to).is_err() {
        return;
    }
    for entry in entries.filter_map(Result::ok) {
        let source = entry.path();
        let target = to.join(entry.file_name());
        if source.is_dir() {
            copy_tree(&source, &target);
        } else if !target.exists() {
            let _ignored = fs::copy(&source, &target);
        }
    }
}
