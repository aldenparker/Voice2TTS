# Security

## Reporting

Report vulnerabilities through the repository's private vulnerability reporting,
or by opening an issue if the problem is not sensitive. Please include the
version (`voice2tts --version`, or the window's title) and, if it helps, the bug
report the window writes — it carries the plan, the settings and the last log
lines, and it redacts your user name.

## What this application does

Voice2TTS processes audio entirely on your machine. Recordings, transcripts and
synthesised speech are never uploaded anywhere.

### Network connections

Every one of these is something you asked for, from the Models page, the first
run panel, or a command. The app never phones home on its own: the update check
runs only when you press the button or run `voice2tts update`.

| Host | When | Why |
|---|---|---|
| `api.github.com`, `github.com` | the update check; `voice2tts update --get` | read the newest release; fetch its installer and `.sha256` |
| `github.com` | the first run; the Models page | the ONNX Runtime from Microsoft's release; the speech detector; the project's own translation models |
| `huggingface.co` | the first run; the Models page | Piper voices (rhasspy), Whisper conversions (Systran) |
| `pypi.org`, `files.pythonhosted.org` | only `voice2tts cuda --get` on Windows | NVIDIA's CUDA runtime libraries, from NVIDIA's own wheels |

Every download is verified against a digest before it is used — the SHA-256
the source publishes, or MD5 where that is all the source publishes (Piper's
voices). No credentials, tokens or identifiers are sent with any request.

### Local data

| Platform | Path | Contents |
|---|---|---|
| Windows | `%LOCALAPPDATA%\Voice2TTS\data` | `settings.toml`, voices, models, translation pairs, the ONNX Runtime, logs |
| Linux | `~/.local/share/voice2tts` (`$XDG_DATA_HOME`) | the same |

`VOICE2TTS_DATA` (or `--data`) moves the whole tree; a portable install points
it beside the binary. The uninstaller on Windows asks once whether to delete it.

The log records what was recognised, at debug level, so that recognition
problems can be debugged. Logs rotate daily and seven are kept. The bug report
the window writes includes the last log lines, which may therefore contain
transcripts — read it before pasting it anywhere public.

## Things worth knowing

**The installer is not code-signed.** Windows SmartScreen will warn on first
run, and antivirus software may flag it. Verify the download against the
published `.sha256` before installing.

**Updates are verified, not signed, and never run by the app.** The updater
compares the downloaded file against the release's `.sha256`, refuses a release
that publishes none, and then tells you where the file is. It does not run it,
on any platform, and it never elevates anything. The trust root is GitHub's TLS
and the repository's access controls — not a code-signing certificate.

**The global keys are ordinary global shortcuts**, registered through the
platform's own mechanism (`global-hotkey`). They are not a keyboard hook;
nothing is logged, and only the configured combinations are seen.

**The virtual cable is yours to install.** On Windows the app recognises
VB-CABLE and proves it carries audio; it does not download or install a driver.
On Linux a PulseAudio or PipeWire null sink does the job, and the README says
how to make one.
