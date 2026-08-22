//! Whether this machine can actually run on the graphics card.
//!
//! # "Available" is not a property of a machine
//!
//! 0.7's `gpupack.usable` checked that two files existed and called that a GPU.
//! It was wrong in both directions: a machine with the files and a driver too
//! old failed at the first utterance, and a machine with the libraries
//! somewhere else on `PATH` was told it had no GPU.
//!
//! The only honest question is the one `CTranslate2` itself asks: **can these
//! libraries be opened by name?** It opens cuBLAS through `LoadLibraryA` or
//! `dlopen` at the moment the first model goes to the device — that is what
//! `cuda-dynamic-loading` means, and it is what lets one binary run on both
//! kinds of machine. So this asks the same question the same way, early, where
//! the answer can be shown in a window instead of thrown in a thread.
//!
//! # The download half lives in `voice2tts-fetch`
//!
//! What to fetch and from where is pure acquisition, and it moved with the
//! rest of the download machinery — see [`voice2tts_fetch::cuda`]. What
//! stays here is the question only this machine can answer.
//!
//! # Why there is an `unsafe` here
//!
//! Because opening a library by name is a foreign-function call and there is no
//! safe way to spell it. It is the one in this workspace, it is four lines, and
//! what it does is ask the operating system whether a name resolves — the
//! handle is closed immediately and nothing is called through it.

use std::sync::OnceLock;

/// The libraries `CTranslate2` opens by name when it puts a model on the GPU.
///
/// **One**, and getting that right matters more than it looks. The name is
/// built in `CTranslate2/src/cuda/cublas_stub.cc` from the CUDA version it was
/// compiled against, and that stub is the only place in the whole library that
/// opens anything by string. `cublasLt` appears nowhere in its source, and
/// cuDNN is not in this build at all — see [`voice2tts_fetch::cuda::WHEELS`].
///
/// An earlier version of this list had all three. On a machine with the CUDA
/// toolkit installed and no cuDNN — the ordinary state of a machine with a
/// graphics card — it would report the GPU unusable and run everything on the
/// processor, six times slower, because a file nothing opens was not there.
/// Probing for more than is opened is not caution; it is a false negative.
///
/// If a future CUDA changes the major version, this is where it changes, and
/// the failure is a message naming the file rather than an exception from
/// inside a stub.
#[cfg(target_os = "windows")]
const LIBRARIES: &[&str] = &["cublas64_12.dll"];

/// The same, as Linux spells it.
#[cfg(not(target_os = "windows"))]
const LIBRARIES: &[&str] = &["libcublas.so.12"];

/// Whether the graphics card can be used, and why not when it cannot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Usable {
    /// Every library opened. Models can go to the device.
    Yes,
    /// This build has no CUDA code in it at all.
    ///
    /// Not a fault and not worth a warning: it is what a CPU-only build is.
    NotBuiltIn,
    /// The build has CUDA and these libraries would not open.
    Missing {
        /// Which ones, by the exact name that was tried.
        names: Vec<&'static str>,
    },
}

impl Usable {
    /// Whether a model can be put on the device.
    #[must_use]
    pub const fn is_yes(&self) -> bool {
        matches!(*self, Self::Yes)
    }

    /// A sentence for the window, or `None` when there is nothing to say.
    ///
    /// A CPU-only build says nothing. Somebody running one is not missing
    /// anything they were promised, and a permanent notice about a feature that
    /// was never in their copy is noise.
    #[must_use]
    pub fn describe(&self) -> Option<String> {
        match *self {
            Self::Yes | Self::NotBuiltIn => None,
            Self::Missing { ref names } => Some(format!(
                "The graphics card cannot be used: {} could not be opened. \
                 Run `voice2tts cuda --get` to fetch it from NVIDIA, or install \
                 the CUDA toolkit. Recognition runs on the processor meanwhile.",
                names.join(", ")
            )),
        }
    }
}

/// Whether the graphics card can be used, asked once.
///
/// Cached: opening libraries is not free, and the answer cannot change while
/// the process is running — a driver installed halfway through a session does
/// not become usable to a program that has already resolved its imports.
#[must_use]
pub fn usable() -> &'static Usable {
    static ANSWER: OnceLock<Usable> = OnceLock::new();
    ANSWER.get_or_init(ask)
}

/// The question, actually asked.
fn ask() -> Usable {
    if !cfg!(feature = "cuda") {
        return Usable::NotBuiltIn;
    }
    let missing: Vec<&'static str> = LIBRARIES
        .iter()
        .copied()
        .filter(|name| !opens(name))
        .collect();
    if missing.is_empty() {
        tracing::info!("the CUDA runtime libraries opened");
        Usable::Yes
    } else {
        tracing::warn!(?missing, "the CUDA runtime libraries did not open");
        Usable::Missing { names: missing }
    }
}

/// Whether the operating system can resolve a library by name.
///
/// The handle is dropped straight away and nothing is called through it. This
/// asks exactly the question `CTranslate2` will ask later, in the same way, so
/// the two cannot disagree.
#[expect(
    unsafe_code,
    reason = "opening a library by name is a foreign call and has no safe \
              spelling. Nothing is called through the handle and it is closed \
              immediately; the whole point is to ask the loader a question."
)]
fn opens(name: &str) -> bool {
    // SAFETY: `Library::new` runs the library's initialisers, which is what
    // makes it unsafe. These are NVIDIA's own runtime libraries, loaded by
    // exactly the name CTranslate2 will load them by moments later — so the
    // initialisers run either way, and running them here means a machine that
    // cannot survive it says so in a window rather than in a stage thread.
    let opened = unsafe { libloading::Library::new(name) };
    match opened {
        Ok(library) => {
            drop(library);
            true
        }
        Err(why) => {
            tracing::debug!(name, %why, "library did not open");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A build with no CUDA in it says nothing, because nothing is missing:
    /// somebody running a processor-only copy was never promised a GPU.
    #[test]
    fn a_build_without_cuda_has_nothing_to_say() {
        assert_eq!(Usable::NotBuiltIn.describe(), None);
        assert_eq!(Usable::Yes.describe(), None);
        assert!(!Usable::NotBuiltIn.is_yes());
    }

    /// The whole value of the `Missing` case is that it names the file. "CUDA
    /// is not available" sends somebody to a search engine; a file name sends
    /// them to the thing that installs it.
    #[test]
    fn a_missing_library_is_named() {
        let missing = Usable::Missing {
            names: vec!["cublas64_12.dll"],
        };
        let said = missing.describe().expect("something to say");
        assert!(said.contains("cublas64_12.dll"), "{said}");
        assert!(said.contains("voice2tts cuda"), "{said}");
    }

    /// Asking is safe to do on any machine, and asking twice gives the same
    /// answer — which is the property the cache exists for.
    #[test]
    fn asking_is_safe_and_stable() {
        let first = usable().clone();
        let second = usable().clone();
        assert_eq!(first, second);
    }

    /// The probe asks for exactly what `CTranslate2` opens. Asking for more is
    /// a false negative: it reported the GPU unusable on a machine where it
    /// worked, because a file nothing opens was not there.
    #[test]
    fn only_what_ctranslate2_opens_is_probed() {
        assert_eq!(LIBRARIES.len(), 1, "{LIBRARIES:?}");
        assert!(
            LIBRARIES.iter().all(|one| one.contains("cublas")),
            "{LIBRARIES:?}"
        );
        assert!(
            !LIBRARIES.iter().any(|one| one.contains("cudnn")),
            "cuDNN is not in this build; probing for it forces the processor"
        );
    }

    /// Every name is one the loader could actually be given. An empty entry or
    /// a path would ask a different question from the one `CTranslate2` asks.
    #[test]
    fn every_library_is_named_as_a_bare_file() {
        for name in LIBRARIES {
            assert!(!name.is_empty());
            assert!(!name.contains('/'), "{name} is a path");
            assert!(!name.contains('\\'), "{name} is a path");
        }
    }
}
