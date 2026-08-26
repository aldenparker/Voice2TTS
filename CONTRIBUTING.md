# Contributing

Thanks for helping. This is a small project with strict habits; the habits are
written down in `PRINCIPLES.md` (the rules and what enforces each) and
`crates/README.md` (where things go and how we work). Read both before writing
code — they are short, and CI enforces most of it.

## Setup

A stable Rust toolchain (`rustup` installs the one `rust-toolchain.toml` names,
with `rustfmt` and `clippy`), CMake, Ninja, a C++17 compiler and `libclang`.
Three native libraries — CTranslate2 with oneDNN, espeak-ng and speexdsp — are
compiled from source on the first build, which takes a while once and is cached
after.

**Windows:** Visual Studio Build Tools (C++ workload), CMake, Ninja, LLVM (for
`libclang`). Set `CARGO_TARGET_DIR` outside OneDrive if the checkout is in it.

**Ubuntu / Debian:**

```bash
sudo apt-get install --no-install-recommends -y \
  cmake ninja-build pkg-config libclang-dev libasound2-dev \
  libfontconfig1-dev libxkbcommon-dev libdbus-1-dev libgl1-mesa-dev libssl-dev
```

(The same list CI uses; `.github/workflows/lint.yml` says what each is for.)

**Fedora:** `cmake ninja-build pkgconf clang-devel alsa-lib-devel
fontconfig-devel libxkbcommon-devel dbus-devel mesa-libGL-devel openssl-devel`.

**Nix:** `nix develop` gives a shell with all of it.

Then:

```bash
cargo build
cargo run -- --help
```

## Before you push

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items
```

CI runs exactly these (`lint.yml`, `test.yml`, `docs.yml`), plus `cargo deny
check bans` (`deny.yml`) and a build-and-install of the Windows setup, the
`.deb` and the `.rpm` on bare images (`package.yml`). Every change to `main`
also republishes the built documentation at
<https://aldenparker.github.io/Voice2TTS/doc/> (`pages.yml`). Green locally is green in
CI, with one exception worth knowing: Linux is checked on a real Linux runner,
and from Windows only `core` and `audio` can be cross-checked (`cargo check -p
voice2tts-core --target x86_64-unknown-linux-gnu`).

Tests never depend on what your machine happens to have downloaded. A test that
needs a model, a device or the network is `#[ignore]` and says so in its
reason; everything else stages a fixture or pretends.

## How work arrives

Types, doc comment and a failing test first; body second. The doc comment
carries the *why* — the reason behind a decision is the part that does not
survive in the code. A pull request that adds a feature without a test that
specifies it, or a `pub` item without a doc comment, will be sent back for
those before anything else is read.

## Where things live

| Path | What |
|---|---|
| `crates/core` | modes, settings, the speech plan, rules — pure, no I/O |
| `crates/audio` | capture, playback, resampling, echo cancellation |
| `crates/fetch` | everything downloadable, including the app's own updates |
| `crates/models` | Whisper, translation, Piper, VAD, phonemisation |
| `crates/engine` | the stage graph, where things live on disk, first run |
| `crates/ui` | the Slint window and tray — renders, never decides |
| `crates/app` | the binary: wiring, logging, command line |
| `xtask/` | `cargo cuda` |
| `vendor/` | a patched copy of one crate, with the reason at its top |
| `packaging/` | the Windows installer script and the Linux desktop entry |
| `tools/` | CI-only scripts; Python lives here and nowhere else |

## Licences

Voice2TTS is GPL-3.0-or-later. A dependency that would change that — or one
whose licence is not known — is a conversation before it is a commit.
`LICENSE.txt` lists the third-party components a shipped binary contains and
downloads; keep it true when you add one.

## Releasing

1. Set the version in the workspace `Cargo.toml` and write the `## [X.Y.Z] -
   YYYY-MM-DD` section in `CHANGELOG.md`. That section **is** the release
   notes — `release.yml` extracts it and fails if it is missing.
2. Push, and wait for every workflow to be green on the commit.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`. `release.yml` verifies again,
   builds the Windows setup (with CUDA) and the `.deb`/`.rpm`, checksums each,
   and creates a **draft** release with the notes.
4. Read the draft, try an asset, publish. The in-app updater — 0.8's, and the
   old 0.7 one — only sees a release once it is published and not a
   pre-release.

Translation models are released separately (`models.yml`, tag `models-N`) and
the app pins the tag it reads in `crates/models/src/translate.rs`.
