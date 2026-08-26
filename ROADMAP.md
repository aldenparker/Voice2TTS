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

## 0.8.0 shipped

Released 2026-08-25, after the by-hand list that used to live here was worked
through on real machines: speech end to end through a real microphone and the
cable, the 0.7 → 0.8 upgrade on a Windows VM, the `.deb` and `.rpm` on real
desktops, `nix build` of both flake packages, and CUDA on other hardware. The
last item — the site, one page for people and the built `cargo doc` under
`/doc/`, published from `main` by `pages.yml` — closed with it:
<https://aldenparker.github.io/Voice2TTS/>. What is still open is below.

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
