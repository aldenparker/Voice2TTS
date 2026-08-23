# Working in the workspace

*Where things go*, *how we work*, *why it is written this way*, and *how the
four packages are made*. `PRINCIPLES.md` at the repository root is the rulebook;
`ROADMAP.md` is what is left to do; `CLAUDE.md` binds anything working in this
tree to both.

## Layout

```
crates/core     modes, settings, the speech plan, substitution rules,
                hotkeys, cable names, versions -- and no I/O at all
crates/audio    capture, playback, resampling, echo cancellation, device
                enumeration, the loopback tone that proves a cable carries audio
crates/fetch    everything downloadable: voices, models, the ONNX Runtime,
                translation pairs, the CUDA runtime, and the app's own updates
crates/models   Whisper, translation, Piper, VAD, Japanese phonemisation,
                and the CUDA question
crates/engine   the stage graph, where things live on disk, first run, the
                Models page, and the one function that turns settings into
                running threads
crates/ui       the window and the tray. Its lints are RELAXED, and that
                is the reason it is a crate -- see below.
crates/app      the binary: wiring, logging, command line
xtask/          build steps cargo cannot take alone: `cargo cuda`
vendor/         the one third-party crate we carry a patched copy of
packaging/      the Windows installer script and the Linux desktop entry
tools/          CI-only scripts (the translation-model converter)
```

### Why `ui` has its own lints

`slint::include_modules!()` pastes tens of thousands of lines of generated code
into whichever crate calls it: indexing, casts, wildcard matches, `pub` items
with no documentation. No generator is going to satisfy three tenets it has
never heard of, and `wildcard_enum_match_arm` is `forbid` at the workspace root,
which by design has no exception.

The choice was to weaken the tenets everywhere or to draw a line the compiler
enforces. `crates/ui/Cargo.toml` is that line. Nothing in there is allowed to
hold a decision — it renders `Plan` and hands every choice back to `engine` —
so the relaxed lints cover code that cannot be wrong about anything the rest of
the app cares about. The hand-written modules in it still turn the lints that
matter back on at the top of each file.

## The one rule

**`core` depends on nothing of ours.** Not `audio`, not `models`, ever.

That is why these are separate crates rather than modules: the arrow is
enforced by the compiler, and a module boundary would only be enforced by
review. It is not theoretical — 0.7's `plan.py` imported the translation
catalogue to work out a language route, which meant the tests for "which voice
is right for this output" quietly needed a model on disk. Four of them passed
on the author's machine and failed in CI for exactly that reason.

If something in `core` seems to need a model or a device, take the answer as an
argument instead.

## Why a rewrite

0.7 was Python, and it shipped. The case for rewriting it was never "Python is
slow" — the hot path was C++ either way. It was two things, both measured on
0.7's own bug reports.

**The deployment model.** Nearly every bug that reached a person rather than CI
came from the gap between a development machine and an installed one: an add-on
pack that resolved its dependencies at runtime and missed one; a `.pyd` that a
status check imported and thereby locked, so the pack could never be repaired;
tests that quietly used models the author happened to have. A single statically
linked binary with the Japanese dictionary compiled in has no add-on pack, no
wheel resolution, no runtime import to lock a file, and no virtual environment
to diverge from. Three of the last four 0.7 bug reports are structurally
impossible here — a different kind of argument from "the types are nicer".

**The types, honestly.** 0.7's worst bugs were two fields that must not both be
true, the same string literal meaning opposite things in two modules, five
modules re-deriving a language and disagreeing, an assignment where a method
call was needed so the app went deaf while reporting ready, and a review hook
that spoke unreviewed text on one failure path and discarded it on another. Each
was fixed in 0.7 with a convention held in place by a linter, after it shipped.
Here each is a compile error, or a type that cannot be constructed wrongly.
`PRINCIPLES.md` is that list, generalised.

Cross-platform came with it: Tkinter plus PyInstaller plus per-OS audio would
have made Linux painful in Python, and it is routine in Rust.

The same engines run underneath: CTranslate2 for Whisper and OPUS-MT, ONNX
Runtime for Piper and Silero, espeak-ng for phonemes. What changed is the
binding — direct, static — and what was substituted was measured, not assumed:
`ct2rs` as shipped built CTranslate2 without oneDNN or OpenMP and was four to
ten times slower than the Python it replaced, which two feature flags fixed.

## Architecture

The decisions that shape everything else. Each is a departure from 0.7, and
each exists because Rust makes a different shape cheap.

**The stage graph.** There is no `Pipeline` object. Each stage is a thread that
exclusively owns its resource, and the channels between them are typed:

```
Listen ──Utterance──▶ Recognise ──Said──▶ Compose ──ToSpeak──▶ Speak
                                             │                   ▲
                                             └──▶ Review ────────┘
                                                  (only when it is on)
```

Streaming replaces the first two with one loop. Review is a stage with the
deadline inside it, not a callback into a window. No locks; the channel element
type is the contract (`Heard` is not `Spoken`); a stage is testable alone. There
is no supervisor: each stage carries its own restart loop (`keep_going`), says
what it is doing and what became of every sentence on the news channel, and a
stage that gives up drops its outbox, which is how everything after it finishes.
Backpressure is decided per link: the capture link drops oldest, the utterance
link blocks, the streaming and listening stages keep their own outboxes so the
microphone is never blocked on the voice.

**Lifecycle in the type, working state at runtime.** `Session` builds;
`Running` has `say()` and `stop()`; submitting to a stopped session does not
compile. What a stage is doing — idle, listening, hearing, thinking, speaking —
is a runtime enum reported per stage and folded by whoever is watching.

**`Fault` and `Advice` are different types.** A fault failed and lives in a
`Result`. Advice means nothing failed but with these settings the output will
be wrong; `plan` produces it and the window shows it beside the setting to fix.

**One binary, CUDA loaded at runtime.** CTranslate2's `cuda-dynamic-loading`
opens cuBLAS by name when a model goes to the device, so the same file runs on
a machine with no NVIDIA anything. Windows has no package manager for the
runtime, so the app offers to fetch it (`voice2tts cuda --get`); Linux gets it
from the distribution. GitHub's runners have no GPU, so the CUDA path is
compile-verified in CI and run-verified only on real hardware.

**No add-on packs.** Japanese phonemisation compiles in via `jpreprocess`,
dictionary and all.

**The platform seam is asymmetric on purpose.** Paths, autostart and single
instance go through one crate each. The virtual microphone is detected on
Windows (only the user can install a driver) and will be created on Linux.
Global hotkeys work on Windows and X11; Wayland needs a portal that some
compositors do not ship, and the answer there is a product one — automatic
voice detection needs no key.

## Commands

```bash
cargo fmt --all                                    # before every commit
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items
cargo check -p voice2tts-core --target x86_64-unknown-linux-gnu
# The same for the crates with native ingredients, given the toolchains they
# need on a non-Linux machine: `voice2tts-audio` wants ALSA's headers,
# `voice2tts-fetch` a C cross-compiler for the TLS stack. CI runs both on a
# real Linux runner either way.
cargo check -p voice2tts-audio -p voice2tts-fetch --target x86_64-unknown-linux-gnu
```

### Building with the GPU

Off by default: it needs the CUDA toolkit present and adds twelve minutes to a
clean build. The release workflow turns it on; locally it is one command:

```bash
cargo cuda
```

That is `cargo build --release -p voice2tts --features cuda` run by `xtask`,
which first sets the two things CTranslate2's CMake needs and nobody should
have to remember: a `CUDA_PATH` with **forward slashes** (the legacy `FindCUDA`
module dies with `Invalid character escape '\P'` on `C:\Program Files\...`,
and that cost an afternoon twice despite being written down), and a
`CUDA_ARCH_LIST` that names Blackwell explicitly (the module's own table stops
at CUDA 11.1, so a newer card would pay a JIT on first load). It finds the
toolkit from `CUDA_PATH`, or the newest one under `C:/Program Files/NVIDIA GPU
Computing Toolkit/CUDA`, or `/usr/local/cuda`, and says which it chose.
Anything after `cargo cuda` goes to `cargo build` unchanged.

Then ask the app, which asks the loader:

```bash
voice2tts cuda        # says whether cuBLAS opens, and what to do if it does not
```

**Not `ct2rs/cudnn`.** See `crates/models/src/cuda.rs`: the only fetchable cuDNN
for Windows ships no import library, so building against it needs a login-gated
download on every machine, for ever -- to accelerate two convolution layers in
front of an encoder that is otherwise all attention and GEMM.

Two more that are run by hand, because they need hardware or a download:

```bash
# What a pass over a growing buffer costs, on this machine. The measurement the
# streaming interval comes from; re-run it when the backend or the model changes.
V2T_MODEL=<a converted whisper directory> V2T_SPEECH=<a wav of speech, 30 s or more> cargo test -p voice2tts-models --test streaming_cost -- --ignored --nocapture

# Whether the virtual cable on this machine actually carries audio. Lists what
# is here and tries every cable it recognises.
cargo test -p voice2tts-audio --test loopback_check -- --ignored --nocapture
```

Both targets are installed by `rust-toolchain.toml`, so the Linux check runs
here without a VM -- **but only for the two crates that are pure Rust.**
`models` pulls in CTranslate2, ONNX Runtime and espeak-ng, all of which compile
C++ from source, and cross-compiling those from Windows needs a Linux toolchain
this machine does not have. So `models` and `app` are Linux-checked in CI and
nowhere else.

That is not a gap to close on this machine. It is the reason `core` and `audio`
hold everything that could plausibly be written in a platform-specific way: the
half of the tree that can be checked here is the half where a cross-platform
mistake is cheap on the day and expensive in month four.

## How work arrives

**Types, doc comment and failing test first; body second**, and only once the
test says what the body has to do. Writing the body first and the test after
produces a test that agrees with the code rather than one that specifies it —
and those two are indistinguishable when green.

```rust
/// What it does, and the reason it does it that way.
///
/// # Errors
///
/// When, and what the caller is expected to do about it.
pub fn parse(_text: &str) -> Result<Self, UnknownValue> {
    todo!("what the body has to do; the tests below say precisely")
}
```

A `todo!()` with a red test beside it is a specification; it is finished in the
same pass, and what is pushed is green. (The milestones that built 0.8 were
written this way with the suite allowed to fail in CI while each was open; that
flag is gone and is not coming back without a reason.)

The doc comment carries the *why*. That is the part that does not survive in
the code, and the reason 0.7's modules were readable two years on.

## Packaging

Four ways to install, and `package.yml` proves three of them on every push —
built, then installed somewhere bare and run. `release.yml` publishes the same
three on a tag, as a draft with the CHANGELOG section as its notes.

| Target | Made by | Proved by |
|---|---|---|
| Windows setup | `packaging/windows/voice2tts.iss` through Inno Setup 6 | installed silently on the runner, `--version`, uninstalled |
| Ubuntu `.deb` | `cargo deb -p voice2tts --no-build` from `[package.metadata.deb]` in `crates/app/Cargo.toml` | `dpkg -c` for the espeak data; installed on `ubuntu:24.04` |
| Fedora `.rpm` | `cargo generate-rpm -p crates/app` from `[package.metadata.generate-rpm]` | `rpm -qlp` for the same; installed on `fedora:latest` |
| Nix flake | `flake.nix` at the root: `nix build` (processor), `nix build .#voice2tts-cuda` (with the card), `nix develop` | evaluated in CI; built by hand |

Three facts every one of them is built around:

- **`espeak-ng-data` must travel with the binary.** espeak-ng is compiled in;
  its twelve megabytes of dictionaries are not, and without them the app cannot
  say a word. `crates/models/build.rs` stages them beside the binary on every
  build — reliably, because `espeak-rs-sys` is a build-dependency of `models`
  and cargo therefore finishes building it first — and each package copies
  them to where `models::espeak` looks: beside the binary, or
  `<prefix>/share/voice2tts`.
- **The packages list what the binary opens by name.** X11, Wayland, GL, EGL,
  xkbcommon are `dlopen`ed, so no tool can derive them from the binary; the
  lists in `crates/app/Cargo.toml` are by hand, and the bare-image installs in
  `package.yml` are what prove them complete.
- **Nothing is downloaded at build time that cannot be handed in.** The Nix
  sandbox has no network. `vendor/jpreprocess-naist-jdic` exists because the
  published crate downloads the Japanese dictionary from its build script;
  ours takes `JPREPROCESS_NAIST_JDIC_ARCHIVE` instead, and `package.yml` builds
  that way on every push so the offline path is never the path nobody has run.

The Windows installer carries 0.7's AppId and removes 0.7's files, shortcuts
and data by name on every install — an upgrade from the Python app lands on one
program, with a fresh start. See the comment block at the top of the `.iss`.

## A note about OneDrive

This repository lives inside OneDrive, and `target/` becomes gigabytes. It is
gitignored, but OneDrive will still try to sync every file in it. Point Cargo
somewhere else:

```powershell
setx CARGO_TARGET_DIR "$env:LOCALAPPDATA\voice2tts-target"
```

```bash
export CARGO_TARGET_DIR="$HOME/.cache/voice2tts-target"
```

## Building the model crates (Windows)

Two things that are not obvious, both found the hard way:

- **`CUDA_TOOLKIT_ROOT_DIR` needs forward slashes.** CMake treats backslash as an
  escape character, so a Windows path dies on `P` in `Program Files` with a
  message that reads like a broken CMake module. `cargo cuda` does this for you.
- **CTranslate2 links against the static CRT.** `-C target-feature=+crt-static`,
  or a wall of `LNK2038`. `.cargo/config.toml` sets it. A useful side effect: the
  shipped binary then needs no Visual C++ redistributable.
