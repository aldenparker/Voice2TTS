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
//!
//! # This script used to race the build it copies from, and lose
//!
//! Cargo runs a crate's build script after a dependency's build script **only
//! when there is an edge between the two scripts** — a `links` key on the
//! dependency, which `espeak-rs-sys` does not declare, or a build-dependency,
//! which is what `Cargo.toml` now declares on it. A build-dependency has to be
//! fully built, `CMake` and dictionaries and all, before this script can be
//! compiled against it, so by the time this runs the data exists. The first
//! version had no such edge, ran in the first seconds of a fresh build, found
//! nothing, and warned that "the next build stages it" — which is a build
//! that does not work the first time, and a shipped binary that cannot speak
//! if the packaging job ever only built once.
//!
//! With the order guaranteed, not finding the data is a failure of this
//! script, and it fails the build saying where it looked rather than
//! warning and carrying on. A binary without its dictionaries cannot speak.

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
            // Rerun only if the copy this came from changes -- a newer
            // espeak-rs-sys, a cleaned target -- not on every build.
            directive!(
                "cargo:rerun-if-changed={}",
                dictionaries.join("phontab").display()
            );
        }
        (dictionaries, profile) => {
            // A failure, and said as one. `espeak-rs-sys` is a build-dependency
            // precisely so that its data exists before this runs; if it is not
            // here the layout has changed, and a binary built anyway would be
            // one that cannot speak -- which is worse than no binary.
            directive!(
                "cargo:warning=espeak-ng-data could not be staged beside the binary: \
                 dictionaries={dictionaries:?}, profile={profile:?}. Looked under {:?} for a \
                 finished `espeak-rs-sys-*` build holding `phontab` and `lang/`. The \
                 build-dependency in Cargo.toml guarantees that build has run, so this is a \
                 changed layout, not timing -- see crates/models/build.rs.",
                build_dirs()
            );
            std::process::exit(1);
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
/// # Only a build that has finished
///
/// Cargo writes a build script's captured stdout to `<root>/output` **after**
/// the script exits, so that file is the one sign the `CMake` build is over. A
/// root without it is a build still running — and copying from one of those
/// is how a truncated `phontab` would be staged and then, because the copy
/// skips files already there, never repaired.
///
/// # Three directories, and two of them are traps
///
/// The build leaves `espeak-ng-data` in three places and they are not the same
/// data. Both traps cost an afternoon, and both were found by running the
/// binary rather than by looking:
///
/// - One copy is **missing `lang/`**, the directory holding every language
///   voice. Staging it gets espeak far enough to enumerate its 350 variant
///   voices, print warnings about all of them, and fail with `Failed to set
///   voice: en-us` — a message about the one thing that is not wrong.
/// - Another has `lang/` and `voices/` and is **missing `phontab`** and every
///   `*_dict`. That one passed the first test, was picked for the release
///   build, and produced `Error processing file '...\phontab'` from a binary
///   whose debug twin worked perfectly.
///
/// So the test is not "does this directory exist", and it is not "does it have
/// the two directories I checked last time" either. It is **does it have the
/// file espeak opens first** — `phontab` — and, of the candidates that do, the
/// one with the most in it. Proved, not present, in a build script.
fn espeak_data() -> Option<PathBuf> {
    let roots: Vec<PathBuf> = build_dirs()
        .iter()
        .filter_map(|builds| fs::read_dir(builds).ok())
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("espeak-rs-sys-"))
        })
        .filter(|root| root.join("output").is_file())
        .collect();

    let mut complete: Vec<(usize, PathBuf)> = roots
        .iter()
        .flat_map(|root| {
            [
                root.join("out").join("build").join("espeak-ng-data"),
                root.join("out").join("espeak-ng").join("espeak-ng-data"),
                root.join("out").join("share").join("espeak-ng-data"),
            ]
        })
        .filter(|path| {
            // `phontab` is the file espeak opens before anything else, and the
            // one it names when it is not there. `lang/` is the other trap.
            path.join("phontab").is_file() && path.join("lang").is_dir()
        })
        .map(|path| (entries_in(&path), path))
        .collect();

    // The fullest, not the last alphabetically. Sorting by name picked
    // `out/share` -- the incomplete one -- which is how a release build came to
    // ship a copy that could not phonemise anything.
    complete.sort();
    complete.pop().map(|(_how_many, path)| path)
}

/// How many entries a directory has, counting one level down.
///
/// A rough measure of "is this the whole thing", and rough is enough: the
/// candidates differ by a hundred files, not by one.
fn entries_in(path: &Path) -> usize {
    fs::read_dir(path).map_or(0, |found| found.filter_map(Result::ok).count())
}

/// `<target>/<profile>/build`, where every build script's output lives.
fn build_dir() -> Option<PathBuf> {
    let out = PathBuf::from(std::env::var_os("OUT_DIR")?);
    // .../<profile>/build/<crate>-<hash>/out
    Some(out.parent()?.parent()?.to_path_buf())
}

/// Everywhere a finished `espeak-rs-sys` build can be: beside us, and — when
/// cargo was given an explicit `--target` — in the host's build directory too.
///
/// The build-dependency that guarantees the order is a *host* build. Without
/// `--target` host and target artefacts share `<target>/<profile>/build`; with
/// it the target's go under `<target>/<triple>/<profile>/build` and the host's
/// stay one level up, and the host's is the one certain to be complete.
fn build_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let Some(beside) = build_dir() else {
        return dirs;
    };
    if let Ok(triple) = std::env::var("TARGET") {
        let without_triple: PathBuf = beside
            .components()
            .filter(|part| part.as_os_str() != triple.as_str())
            .collect();
        if without_triple != beside {
            dirs.push(without_triple);
        }
    }
    dirs.push(beside);
    dirs
}

/// `<target>/<profile>`, where the binaries end up.
fn profile_dir() -> Option<PathBuf> {
    Some(build_dir()?.parent()?.to_path_buf())
}

/// Copy a directory tree, skipping files that are already there.
///
/// Not a general-purpose copy: espeak's data is a flat-ish tree of small files
/// that rarely change between builds, so "already there, same size" is the
/// common case and re-copying twelve megabytes on every `cargo test` is not.
/// Same size, not merely present: the first version skipped anything present,
/// so a newer `espeak-rs-sys` could never refresh a staged `phontab`, and a
/// phoneme table from one version beside dictionaries from another is exactly
/// the `Error processing file 'phontab'` the module documents.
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
            continue;
        }
        let stale = match (fs::metadata(&source), fs::metadata(&target)) {
            (Ok(source_meta), Ok(target_meta)) => source_meta.len() != target_meta.len(),
            (Ok(_), Err(_)) => true,
            (Err(_), _) => false,
        };
        if stale && let Err(why) = fs::copy(&source, &target) {
            // A partial stage is never repaired silently: said once per build.
            directive!(
                "cargo:warning=espeak data: {} could not be staged: {why}",
                target.display()
            );
        }
    }
}
