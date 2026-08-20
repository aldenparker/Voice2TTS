//! Does `jpreprocess` phonemise Japanese with no downloaded dictionary?
//!
//! This is the check with the largest payoff. If it passes, 0.7's entire
//! Japanese add-on stops existing: no 340 MB download, no wheel resolution, no
//! transitive `pydantic` to miss, no `.pyd` locked by our own import check, no
//! "restart to finish installing". Three of the last four bug reports came from
//! that subsystem, and this deletes it.
//!
//! `jpreprocess-naist-jdic` compiles the dictionary into the binary, so the
//! only cost is size.

use crate::Outcome;

/// "Good afternoon" -- the same string 0.7's tests used, so the output is
/// comparable to what pyopenjtalk produced: `k o N n i ch i w a`.
const HELLO: &str = "こんにちは";

/// The one that needed the sudachi dictionary in 0.7. 人 reads as hitori,
/// futari or nin depending on context, and getting it wrong produced 0.0 s of
/// audio -- silently. Worth checking a Rust reimplementation handles it.
const AMBIGUOUS: &str = "一人で行きます";

pub fn check() -> Outcome {
    // `with_dictionaries`, not the deprecated `from_config`. The dictionary is
    // `Bundled` -- compiled into this binary by jpreprocess-naist-jdic, which is
    // the whole point: nothing is downloaded and nothing can be missing.
    let dictionary = match jpreprocess::SystemDictionaryConfig::Bundled(
        jpreprocess::kind::JPreprocessDictionaryKind::NaistJdic,
    )
    .load()
    {
        Ok(d) => d,
        Err(e) => return Outcome::Fail(format!("the bundled dictionary will not load: {e}")),
    };
    let jp = jpreprocess::JPreprocess::with_dictionaries(dictionary, None);

    let mut results = Vec::new();
    for text in [HELLO, AMBIGUOUS] {
        match jp.extract_fullcontext(text) {
            Ok(labels) if labels.is_empty() => {
                return Outcome::Fail(format!("{text:?} produced no labels at all"));
            }
            Ok(labels) => results.push(format!("{text} -> {} labels", labels.len())),
            Err(e) => return Outcome::Fail(format!("{text:?} failed: {e}")),
        }
    }

    Outcome::Pass(format!("{} -- no download, dictionary compiled in", results.join("; ")))
}
