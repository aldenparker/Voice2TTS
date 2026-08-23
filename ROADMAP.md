# Roadmap

**0.8.0 is the Rust rewrite, cross-platform, and it is what ships now.** This
document says what is still open. How the app is built and why it is shaped the
way it is lives in `crates/README.md`; the rules, in `PRINCIPLES.md`; what each
release changed, in `CHANGELOG.md`.

## What 0.8 is

A cross-platform Voice2TTS with the whole signal chain, both translation
methods, both recognition modes, echo cancellation so it listens while it
speaks, a settings window and a tray — on Windows and Linux, from one binary
that uses the GPU when the machine has one. Installed from a Windows setup, an
Ubuntu `.deb`, a Fedora `.rpm`, or a Nix flake.

## What 0.8 is not

- **No Voice Studio.** Record, dataset, train, design, bake. It is a second
  application sharing a binary, its Linux story is a separate problem, and it
  returns in 0.9.
- **No migration from 0.7.** 0.8 reads nothing 0.7 wrote. The Windows installer
  removes 0.7's program, settings, voices and caches by name and starts fresh.
- **No profiles.** Three-quarters built in 0.7 and read by nothing. If it comes
  back it comes back designed.

## Remaining before 0.8.0 is called done

Written now, unverified in the order it says. Each line is a thing somebody
has to do by hand on a machine; CI proves what it can (every push builds and
installs the three packages on bare images — see `.github/workflows/package.yml`).

1. **Speech.** Say something into a real microphone and hear it come out of the
   virtual cable on the far end. Every end-to-end test so far was typed, pasted
   or synthesised.
2. **The upgrade from 0.7, on a Windows VM.** Install 0.7.0, let its updater
   offer 0.8.0 (or run the setup with `/SILENT /SUPPRESSMSGBOXES /NORESTART
   /relaunch=1`), and check: one entry in Programs and Features, the 0.7 files
   and shortcuts gone, the Run value gone, `%LOCALAPPDATA%\Voice2TTS\data`
   untouched, the app started. Then uninstall and see the one prompt.
3. **Linux, for real.** The `.deb` on an Ubuntu desktop and the `.rpm` on a
   Fedora desktop, with a display and a sound server: the window appears, the
   tray icon appears, audio devices list, a voice speaks.
4. **`nix build`.** `flake.nix` was written on a machine without nix and
   evaluated in CI; the first build is the test. Expected snags are written at
   the top of the file.
5. **CUDA on a machine that is not this one.** A card that is not an RTX 5080,
   a driver that is not 610.47, and `voice2tts cuda --get` on a machine with no
   toolkit on `PATH`.
6. **A GitHub Pages site, last.** One page that explains the program from the
   user's side, and one carrying the built `cargo doc`. Deployed from `main`
   only, by its own workflow.

## Known gaps, carried into 0.8.x

- **Wayland push-to-talk.** `global-hotkey` covers X11. Wayland needs the
  `GlobalShortcuts` portal, which wlroots compositors do not ship; the honest
  fallback is to say the keys will not work and recommend automatic detection,
  and that sentence is not written yet.
- **Creating the virtual microphone on Linux.** `core::cable` recognises a null
  sink by name; making one (`pactl load-module module-null-sink`) is documented
  for the person rather than done by the app.
- **The binary is large** — about 156 MB, 175 with CUDA. It is what is in it:
  CTranslate2, oneDNN, espeak-ng, a 50 MB Japanese dictionary and a GUI toolkit,
  all statically linked. That is the one-binary decision showing up on the
  disk, and it is the trade that deleted 0.7's five add-on packs.
- **Not Flatpak.** Its sandbox fights both PipeWire device creation and global
  shortcuts, which are two of the four things this app does.

## After 0.8

- **0.9 — Voice Studio.** Record, dataset, train, design, bake. The trainer
  stays Python out of process, with a typed protocol instead of parsed stdout.
- **Backlog.** Code signing. Multilingual recognition beyond the English models.
  Sentence-level pipelining. Profiles, if they come back designed. Semantic
  voice axes. Localisation, which is worth little before multilingual
  recognition. A winget manifest.
- **Deliberately not doing.** A soundboard — plenty of apps do it, and it pulls
  the product away from being a voice.
