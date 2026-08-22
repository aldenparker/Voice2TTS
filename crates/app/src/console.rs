//! The terminal a windowed build was started from, if any.
//!
//! A Windows program built with `windows_subsystem = "windows"` gets no
//! console of its own, which is what a double-click from Explorer wants. Run
//! from a terminal, though, `voice2tts models` would print nothing at all:
//! stdout and stderr point nowhere. `AttachConsole(ATTACH_PARENT_PROCESS)`
//! borrows the terminal's console for the life of the process, and the
//! standard streams find it on their next write. Started from Explorer there
//! is no parent console, the call fails, and nothing changes -- which is the
//! right answer there. On every other platform the binary is an ordinary
//! console program and there is nothing to do.
//!
//! The known cost: a terminal that started the process has already printed
//! its next prompt by the time the first line arrives, so output lands after
//! it. That is what every windowed-with-console program on Windows does, and
//! the alternative -- two binaries -- is a second thing to ship, sign and
//! update.

/// Borrow the parent terminal's console, when there is one.
#[cfg(windows)]
pub(crate) fn attach_parent() {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};

    #[expect(
        unsafe_code,
        reason = "one Win32 call that takes a process id and touches no memory of ours"
    )]
    // SAFETY: `AttachConsole` takes a process id by value and returns a BOOL;
    // it neither reads nor writes memory we own. A `0` return means "no parent
    // console", which is the Explorer case and is not an error.
    let _attached = unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
}

/// Nothing to do: the binary already has the console it was started with.
#[cfg(not(windows))]
pub(crate) const fn attach_parent() {}
