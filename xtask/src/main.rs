//! The steps a build needs that cargo cannot take for itself.
//!
//! One command today: `cargo cuda`, which is
//! `cargo build --release -p voice2tts --features cuda` with the environment
//! `CTranslate2`'s build needs already set. Those two settings cannot live anywhere inside the build — a
//! build script sets no environment for another crate's build script, and
//! `.cargo/config.toml` can set a literal but not compute one — so they live
//! here, in the one place that runs *before* cargo does: an alias in
//! `.cargo/config.toml` that runs this binary, which then runs cargo.
//!
//! # What it fixes, and why by hand was not good enough
//!
//! - **`CUDA_PATH` with backslashes breaks `CMake`.** The toolkit's installer
//!   sets `CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`,
//!   `ct2rs` hands it to `CMake` as `CUDA_TOOLKIT_ROOT_DIR`, and `CMake`'s legacy
//!   `FindCUDA` interpolates it into a string and stops with `Invalid character
//!   escape '\P'`. The fix is one character per separator, and it was written
//!   down twice and still cost an afternoon the third time, because a note in
//!   a document is not a guard. This is the guard.
//! - **`CUDA_ARCH_LIST` defaults to `Common`**, whose table stops at CUDA 11.1:
//!   a card newer than Ampere pays a JIT on every first load. Blackwell is
//!   named explicitly here, as the release workflow already did.
//!
//! Anything after `cargo cuda` on the command line is passed to `cargo build`
//! unchanged: `cargo cuda --locked` is what the release workflow runs.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// The architectures the device code is compiled for when nobody says.
///
/// Turing through Blackwell. `ct2rs` turns 10.0 and above into an explicit
/// `-gencode`, which is the only way the legacy module reaches a card newer
/// than its own table.
const ARCHES: &str = "7.5;8.0;8.6;8.9;9.0;12.0";

/// Where the Windows installer puts toolkits, one directory per version.
const WINDOWS_TOOLKITS: &str = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA";

/// Where a Linux install is, when it is where everybody puts it.
const LINUX_TOOLKIT: &str = "/usr/local/cuda";

fn main() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    match arguments.next().as_deref() {
        Some("cuda") => cuda(arguments.collect()),
        Some(other) => {
            say(&format!("xtask: no such task `{other}`; there is `cuda`"));
            ExitCode::FAILURE
        }
        None => {
            say("xtask: say which task -- `cargo cuda`");
            ExitCode::FAILURE
        }
    }
}

/// `cargo build --release -p voice2tts --features cuda`, with `CMake`'s
/// environment made right first.
fn cuda(passthrough: Vec<String>) -> ExitCode {
    let Some(toolkit) = toolkit() else {
        say(
            "xtask: no CUDA toolkit found. Set CUDA_PATH to the toolkit directory (the one \
             holding include/cuda.h), or install it where the installer puts it.",
        );
        return ExitCode::FAILURE;
    };
    let toolkit = forward_slashes(&toolkit);
    let arches = std::env::var("CUDA_ARCH_LIST").unwrap_or_else(|_unset| ARCHES.to_owned());
    say(&format!(
        "xtask: CUDA toolkit {toolkit}; architectures {arches}; building voice2tts --release \
         --features cuda"
    ));

    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = Command::new(cargo)
        .args([
            "build",
            "--release",
            "-p",
            "voice2tts",
            "--features",
            "cuda",
        ])
        .args(passthrough)
        // Every name ct2rs looks at, so none of them can disagree with the
        // others and none can arrive with backslashes.
        .env("CUDA_PATH", &toolkit)
        .env("CUDA_TOOLKIT_ROOT_DIR", &toolkit)
        .env("CUDA_ARCH_LIST", &arches)
        .status();
    match status {
        Ok(done) if done.success() => ExitCode::SUCCESS,
        Ok(_failed) => ExitCode::FAILURE,
        Err(why) => {
            say(&format!("xtask: cargo could not be run: {why}"));
            ExitCode::FAILURE
        }
    }
}

/// The toolkit directory: what the environment says, else where installers
/// put it, newest version first.
///
/// Proved by `include/cuda.h`, which is what `ct2rs` itself checks, so a
/// directory this accepts is one the build will accept.
fn toolkit() -> Option<PathBuf> {
    let named = ["CUDA_PATH", "CUDA_TOOLKIT_ROOT_DIR", "CUDA_ROOT"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from);
    let mut installed: Vec<PathBuf> = std::fs::read_dir(WINDOWS_TOOLKITS)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .collect()
        })
        .unwrap_or_default();
    // `v12.9` sorts after `v12.10` as text; newest-last needs the numbers.
    installed.sort_by_key(|path| version_of(path));
    installed.reverse();
    installed.push(PathBuf::from(LINUX_TOOLKIT));
    named
        .chain(installed)
        .find(|path| path.join("include").join("cuda.h").is_file())
}

/// `v12.9` → `(12, 9)`, for sorting toolkits newest first.
fn version_of(path: &Path) -> (u32, u32) {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let mut parts = name.trim_start_matches('v').split('.');
    let major = parts.next().and_then(|part| part.parse().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|part| part.parse().ok()).unwrap_or(0);
    (major, minor)
}

/// The path with every backslash made a forward slash, as `CMake` wants it.
fn forward_slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// A line to whoever ran the command. Standard error, so that a script
/// capturing cargo's output sees only cargo's.
fn say(line: &str) {
    let mut err = std::io::stderr();
    // A terminal that has gone away is not this tool's problem.
    let _written = writeln!(err, "{line}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toolkit_versions_sort_by_number_not_text() {
        let mut versions = [
            PathBuf::from("C:/t/v12.9"),
            PathBuf::from("C:/t/v12.10"),
            PathBuf::from("C:/t/v11.8"),
        ];
        versions.sort_by_key(|path| version_of(path));
        let names: Vec<&str> = versions
            .iter()
            .filter_map(|path| path.file_name().and_then(|name| name.to_str()))
            .collect();
        assert_eq!(names, ["v11.8", "v12.9", "v12.10"]);
    }

    #[test]
    fn backslashes_become_forward_slashes() {
        assert_eq!(
            forward_slashes(Path::new(r"C:\Program Files\NVIDIA\CUDA\v12.9")),
            "C:/Program Files/NVIDIA/CUDA/v12.9"
        );
    }
}
