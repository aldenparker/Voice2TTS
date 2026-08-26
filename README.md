# Voice2TTS

Speak into your microphone, and the person on the other end of the call hears
a synthetic voice say what you said — in your language or in theirs.

```
  you ──▶ recognise ──▶ (correct) ──▶ (translate) ──▶ (correct) ──▶ speak ──▶ virtual microphone ──▶ Discord, a game, a call
```

Everything runs on your machine. Nothing you say is sent anywhere.

The website is [aldenparker.github.io/Voice2TTS](https://aldenparker.github.io/Voice2TTS/) —
this page for people, plus the built
[code documentation](https://aldenparker.github.io/Voice2TTS/doc/).

One program, Windows and Linux, that uses your graphics card when you have one
and the processor when you do not. 0.8 is a complete rewrite in Rust; it
replaces the 0.7 Python app, and the first start after updating is a fresh one
(see **Updating from 0.7** below).

## Install

| | |
|---|---|
| **Windows** | Download `Voice2TTS-0.8.0-setup.exe` from the [latest release](https://github.com/aldenparker/Voice2TTS/releases/latest) and run it. Per-user, no administrator. SmartScreen will warn the first time: the installer is not code-signed; the `.sha256` beside it is how to check it. |
| **Ubuntu / Debian** | `sudo apt install ./voice2tts_0.8.0-1_amd64.deb` |
| **Fedora** | `sudo dnf install ./voice2tts-0.8.0-1.x86_64.rpm` |
| **Nix** | `nix build github:aldenparker/Voice2TTS` (or `nix run`) for the processor build; `nix build github:aldenparker/Voice2TTS#voice2tts-cuda` for the one that uses the card (needs `allowUnfree`, and compiles CUDA device code for a while). Builds from source; see `flake.nix`. |
| **From source** | `cargo build --release -p voice2tts` — see [`crates/README.md`](crates/README.md) for the native dependencies, and `cargo cuda` for the GPU build. |

Then start it: from the Start menu or desktop on Windows, `voice2tts` anywhere
else. It lives in the notification area; the window is where the settings are.

### The first run

The installer carries no models, no voices and no ONNX Runtime, so the first
run says what is missing and offers to fetch it: the ONNX Runtime (about
10 MB), the speech detector (2 MB), a recognition model (the default `base` is
about 145 MB) and one voice for your language (about 63 MB). Everything comes
from its publisher and is verified before it is used. After that it is ready.

### The cable

The synthetic voice has to reach the other program as if it were a microphone,
which takes a virtual audio device:

- **Windows:** [VB-CABLE](https://vb-audio.com/Cable/) (donationware, install it
  yourself). Voice2TTS recognises it, picks it as the speaker, and proves it
  carries audio by playing a tone through it and listening for it on the way
  back.
- **Linux:** a null sink does the job, no install:
  `pactl load-module module-null-sink sink_name=voice2tts sink_properties=device.description=Voice2TTS`.
  Its monitor source is the microphone the other program listens to.

Then in Discord (or whatever): input device → the cable. Voice2TTS's own
**monitor** setting plays the voice to your headphones too, so you hear what
they hear.

## Using it

Everything below is in the window, under the tab named.

**Recognition.** Two modes. *Wait for a sentence* listens for a pause and speaks
the whole utterance with its natural intonation. *Speak while talking* speaks
each phrase as soon as two readings agree on it — about two seconds behind you,
for as long as you talk, at roughly half a processor core — and keeps listening
while it speaks. Either way the microphone stays open while the voice plays:
the echo canceller takes the voice back out of what the microphone hears.

**Triggers.** Push-to-talk (hold a key), automatic (the detector hears speech
start), or both. Three global keys: talk, speak the clipboard, stop what is
being said. They work anywhere the platform lets a global shortcut work — on
Linux under Wayland that is not everywhere, and automatic detection needs no
key.

**Voice.** Pick a voice for the language that is spoken; the Models page lists
what is installed and what can be fetched. Japanese works out of the box —
its phonemiser and dictionary are compiled in.

**Translate.** Off, by the recogniser (Whisper translates to English, no
download), or by downloaded models (any published pair, both directions). The
page says up front which voice speaks the target language and why a
combination will not work, and the plan at the bottom of the window says what
will actually happen with the current settings.

**Words.** Two lists of corrections: what the recogniser mishears (applied
before translation) and what the voice says badly (after). Each rule is
exact-word or anywhere, literal or pattern.

**Review.** Optionally, every sentence waits in the window for a look before
it is spoken, with a deadline — silence means do not say it.

**Models.** Everything downloadable in one place: installed, published, remove,
fetch. Nothing is fetched without asking.

**The graphics card.** The shipped binary uses CUDA when the runtime is there.
On Windows, `voice2tts cuda` says whether it is and `voice2tts cuda --get`
fetches NVIDIA's runtime libraries (about a gigabyte, from NVIDIA's own
wheels); on Linux, install your distribution's CUDA runtime packages. A card
makes recognition several times faster; it does not make streaming cheaper,
which was measured and is why the default is what it is.

### From the command line

`voice2tts --help` lists them. The useful ones: `transcribe` a WAV, `say` text
to a WAV, `devices`, `voices`, `models`, `pairs`, `plan` (what the app would do
with the current settings), `cuda`, `update`, and `run` — the whole thing with
no window, for a headless machine or a terminal.

## Updating

The window's **Check for updates** button, or `voice2tts update`, asks GitHub
for the newest release. If there is one, and it publishes a checksum for this
platform's package, `voice2tts update --get` downloads and verifies it into the
data directory and tells you what to do with it — run the setup on Windows,
`sudo apt install ./…` or `sudo dnf install ./…` on Linux. **The app never
runs an installer itself**, and it never elevates anything.

### Updating from 0.7

0.7 was the Python version. Its own updater will offer you 0.8.0, and its
installer upgrades 0.7 in place: one program in Apps & Features, 0.7's files,
shortcuts and sign-in entry removed.

It is a **fresh start**: 0.8 reads nothing 0.7 wrote, and the installer removes
0.7's settings, downloaded voices, models and caches. The first run fetches
what it needs again, and your word lists and key bindings want re-entering.
Nothing about this is subtle, and it is deliberate — one settings file, one
schema, one parser.

## Where things live

| Platform | Path |
|---|---|
| Windows | `%LOCALAPPDATA%\Voice2TTS\data` |
| Linux | `~/.local/share/voice2tts` (`$XDG_DATA_HOME`) |

Settings (`settings.toml`), voices, models, translation pairs, the ONNX Runtime
and logs, all under that one root. `VOICE2TTS_DATA` (or `--data`) moves it —
point it beside the binary for a portable install. The Windows uninstaller
asks once whether to delete it.

## When something is wrong

- **Nothing is spoken and the log says `phontab`** — the `espeak-ng-data`
  directory is missing from beside the binary (or `/usr/share/voice2tts`). A
  package without it is a packaging bug; please report it.
- **The voice sounds wrong for the language** — read the plan at the bottom of
  the window; it names the voice, the language it speaks, and what to change.
- **The far end hears nothing** — the cable. The Audio page proves whether
  the chosen speaker carries audio.
- **The window will not open on Linux** — it needs a display and the usual
  desktop libraries; the package declares them. `voice2tts run` works without
  a display.
- **Anything else** — the window's bug report button writes everything useful
  into one text and opens an issue with it; or `voice2tts plan` on a terminal.

## Licence

GPL-3.0-or-later. See [`LICENSE.txt`](LICENSE.txt) for the third-party
components a build contains and downloads, and [`COPYING`](COPYING) for the
text. Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md). Security:
[`SECURITY.md`](SECURITY.md).
