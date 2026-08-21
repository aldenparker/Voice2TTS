//! Reading the settings file, once, at the edge.
//!
//! # A file that will not parse is not a fresh install
//!
//! 0.7's `config.py:481` replaced the entire configuration with defaults on any
//! load failure and carried on — and then the next Save overwrote the original.
//! A stray character cost somebody every rule and every device choice they had
//! ever set, silently, in the background.
//!
//! Here the two cases are different outcomes. **Absent** is a fresh install:
//! defaults, no complaint, nothing to say. **Present and unreadable** is a
//! fault: the app says which file and what is wrong with it, and *does not
//! write over it*.

use std::path::Path;

use voice2tts_core::advice::Advice;
use voice2tts_core::settings::{RawSettings, Settings};

/// Why the settings file could not be read.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SettingsFault {
    /// The file is there and cannot be read.
    #[error("{path} cannot be read: {why}")]
    Unreadable {
        /// Which file.
        path: String,
        /// What the filesystem said.
        why: String,
    },
    /// The file could not be written.
    ///
    /// Its own variant rather than a log line, because a settings window whose
    /// Save button quietly did nothing is worse than one that has no Save
    /// button at all.
    #[error("{path} cannot be written: {why}")]
    Unwritable {
        /// Which file.
        path: String,
        /// What the filesystem said.
        why: String,
    },
    /// The file is there and is not valid TOML, or has a key we do not know.
    ///
    /// Deliberately **not** recovered from. Starting with defaults over a file
    /// somebody spent an evening on, and then saving over it, is the 0.7
    /// behaviour this type exists to prevent.
    #[error(
        "{path} is not a settings file this build understands: {why}\n\
         Nothing has been changed. Fix the line above, or move the file aside \
         to start fresh."
    )]
    NotSettings {
        /// Which file.
        path: String,
        /// What the parser said, including the line.
        why: String,
    },
}

/// Read the settings, or start fresh if there are none yet.
///
/// The advice is every repair that was made on the user's behalf. It is
/// returned rather than logged because the caller has to *show* it — see
/// [`voice2tts_core::settings`].
///
/// # Errors
///
/// [`SettingsFault`] when a file exists and cannot be used. A file that does
/// not exist is not an error; it is a first run.
pub fn load(path: &Path) -> Result<(Settings, Vec<Advice>), SettingsFault> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            tracing::info!(file = %path.display(), "no settings yet; starting with defaults");
            return Ok(RawSettings::default().parse());
        }
        Err(why) => {
            return Err(SettingsFault::Unreadable {
                path: path.display().to_string(),
                why: why.to_string(),
            });
        }
    };

    let raw: RawSettings =
        toml::from_str(&text).map_err(|why| SettingsFault::NotSettings {
            path: path.display().to_string(),
            why: why.to_string(),
        })?;

    let (settings, advice) = raw.parse();
    for one in &advice {
        // Logged AND returned. The log is for the bug report; the return value
        // is for the person looking at the window. 0.7 had only the first.
        if one.is_serious() {
            tracing::warn!(advice = %one, "the settings file was repaired");
        } else {
            tracing::info!(advice = %one, "the settings file was repaired");
        }
    }
    Ok((settings, advice))
}

/// Read the settings file exactly as it is, with nothing checked.
///
/// For the settings window, which edits the *file* rather than the checked
/// value — see `voice2tts_ui::form`. Everything else wants [`load`].
///
/// # Errors
///
/// [`SettingsFault`] when a file exists and cannot be used. A file that does
/// not exist is not an error; it is a first run, and comes back as the
/// defaults.
pub fn raw(path: &Path) -> Result<RawSettings, SettingsFault> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RawSettings::default());
        }
        Err(why) => {
            return Err(SettingsFault::Unreadable {
                path: path.display().to_string(),
                why: why.to_string(),
            });
        }
    };
    toml::from_str(&text).map_err(|why| SettingsFault::NotSettings {
        path: path.display().to_string(),
        why: why.to_string(),
    })
}

/// Write the settings file.
///
/// # Written whole, or not at all
///
/// To a temporary file beside it, then renamed. A process that is killed
/// halfway through writing a settings file leaves a truncated one, and the app
/// that reads it next refuses to start — which is a worse outcome than the
/// crash that caused it.
///
/// # Errors
///
/// [`SettingsFault::Unwritable`] naming the file and what the filesystem said.
/// Returned rather than logged: a Save button that quietly did nothing is
/// worse than no Save button.
pub fn save(path: &Path, settings: &RawSettings) -> Result<(), SettingsFault> {
    let refused = |why: &dyn std::fmt::Display| SettingsFault::Unwritable {
        path: path.display().to_string(),
        why: why.to_string(),
    };

    let text = toml::to_string_pretty(settings).map_err(|why| refused(&why))?;
    let beside = path.with_extension("toml.writing");
    std::fs::write(&beside, text).map_err(|why| refused(&why))?;
    std::fs::rename(&beside, path).map_err(|why| refused(&why))?;
    tracing::info!(file = %path.display(), "settings saved");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::modes::TriggerMode;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir()
            .join("voice2tts-tests")
            .join("settings");
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        let path = dir.join(name);
        let _ignored = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn no_file_is_a_first_run_not_a_failure() {
        let (settings, advice) = load(&scratch("absent.toml")).expect("a first run");
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Ptt);
    }

    #[test]
    fn a_file_is_read() {
        let path = scratch("good.toml");
        std::fs::write(&path, "trigger = \"vad\"\n").expect("writable");
        let (settings, advice) = load(&path).expect("valid settings");
        assert!(advice.is_empty(), "{advice:?}");
        assert_eq!(settings.trigger(), TriggerMode::Vad);
    }

    /// The 0.7 bug. A file that will not parse must not become defaults, and
    /// must not be overwritten.
    #[test]
    fn a_broken_file_is_refused_rather_than_replaced() {
        let path = scratch("broken.toml");
        let original = "trigger = \"vad\"\nthis line is not toml\n";
        std::fs::write(&path, original).expect("writable");

        let refused = load(&path);
        assert!(
            matches!(refused, Err(SettingsFault::NotSettings { .. })),
            "{refused:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("still there"),
            original,
            "the user's file was modified"
        );
    }

    /// The message has to say what to do about it, not only what went wrong.
    #[test]
    fn the_refusal_says_what_to_do() {
        let fault = SettingsFault::NotSettings {
            path: "settings.toml".to_owned(),
            why: "expected an equals sign at line 2".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("Nothing has been changed"), "{said}");
        assert!(said.contains("move the file aside"), "{said}");
    }

    /// What the window edits is the file, so what it saves has to read back as
    /// the same file.
    #[test]
    fn what_is_saved_is_what_is_read_back() {
        let path = scratch("saved.toml");
        let mut raw_settings = RawSettings::default();
        raw_settings.trigger = Some("vad".to_owned());
        raw_settings.threads = Some(8);
        save(&path, &raw_settings).expect("writable");

        let read_back = raw(&path).expect("what we just wrote");
        assert_eq!(read_back.trigger.as_deref(), Some("vad"));
        assert_eq!(read_back.threads, Some(8));

        let (settings, advice) = read_back.parse();
        assert_eq!(settings.trigger(), TriggerMode::Vad);
        assert!(advice.is_empty(), "{advice:?}");
    }

    /// A file that is not there is a first run, not a failure — the same
    /// answer `load` gives, because they are the same question.
    #[test]
    fn no_file_reads_as_the_defaults() {
        let raw_settings = raw(&scratch("never-written.toml")).expect("a first run");
        assert_eq!(raw_settings.trigger, None);
    }

    /// Saving must not be able to leave half a file behind. A process killed
    /// mid-write would otherwise leave one the app refuses to start from.
    #[test]
    fn saving_leaves_no_half_written_file_beside_it() {
        let path = scratch("atomic.toml");
        let raw_settings = RawSettings::default();
        save(&path, &raw_settings).expect("writable");
        assert!(
            !path.with_extension("toml.writing").exists(),
            "the temporary file was left behind"
        );
    }

    /// A repair reaches the caller, so the interface can show it. In 0.7 it
    /// reached only the log.
    #[test]
    fn repairs_come_back_rather_than_only_being_logged() {
        let path = scratch("repaired.toml");
        std::fs::write(&path, "trigger = \"telepathy\"\n").expect("writable");
        let (settings, advice) = load(&path).expect("a repairable file");
        assert_eq!(settings.trigger(), TriggerMode::Ptt);
        assert_eq!(advice.len(), 1, "{advice:?}");
    }
}
