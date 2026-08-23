# Working in the workspace

The 0.8 rewrite. `RUST_REWRITE.md` at the repository root says *why*; this says
*where things go* and *how we work*.

## Layout

```
crates/core     modes, settings, the speech plan, substitution rules,
                hotkeys, cable names, versions -- and no I/O at all
crates/audio    capture, playback, resampling, device enumeration, the
                loopback tone that proves a cable carries audio
crates/models   Whisper, translation, Piper, VAD, Japanese phonemisation,
                everything downloadable, and the CUDA question
crates/engine   the stage graph, where things live on disk, and the one
                function that turns settings into running threads
crates/ui       the window and the tray. Its lints are RELAXED, and that
                is the reason it is a crate -- see below.
crates/app      the binary: wiring, logging, command line
packaging/      the Windows installer script and the Linux desktop entry
legacy/         the 0.7 Python app. A catalogue of features and measured
                facts -- not a specification, and not run. Deleted before
                this branch merges back.
```

0.8 is a rethink, not a port. Read `legacy/` to find out *what* the app does and
what was actually measured; treat *how* it does it as one answer among several,
and usually one shaped by what Python made easy.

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
the app cares about.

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

## Commands

```bash
cargo fmt --all                                    # before every commit
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps --open             # the docs are half the point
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
and that cost an afternoon in M0 and again in M8 despite being written down),
and a `CUDA_ARCH_LIST` that names Blackwell explicitly (the module's own table
stops at CUDA 11.1, so a newer card would pay a JIT on first load). It finds
the toolkit from `CUDA_PATH`, or the newest one under `C:/Program Files/NVIDIA
GPU Computing Toolkit/CUDA`, or `/usr/local/cuda`, and says which it chose.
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
# What a pass over a growing buffer costs, on this machine. The measurement
# M5's interval comes from; re-run it when the backend or the model changes.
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

## The skeleton convention

Work arrives as **types, signatures, doc comments and failing tests**. The
bodies are `todo!()`.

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

A `todo!()` with a red test beside it is a specification. An empty function with
a green test is a lie. `cargo test` is therefore **expected to fail** while a
milestone is open.

That was true through M0–M8 and `rust.yml` carried a `continue-on-error` for it.
Every milestone is written now, so the flag is gone and the suite is enforced. A
new milestone that needs it back should put it back deliberately, and take it
off again on the way out.

**The order still holds now that bodies get written in the same pass.** Types,
doc comment and failing test first; body second, and only once the test says
what the body has to do. Writing the body first and the test after produces a
test that agrees with the code rather than one that specifies it — and those
two are indistinguishable when green.

The doc comment carries the *why*. That is the part that does not survive in
the code, and the reason 0.7's modules are readable two years on.

## The principles

**`PRINCIPLES.md` at the repository root is the full set**, and it states the
enforcement tier for each one -- compiler, lint, test, or review. What follows is
the three original tenets in detail; the document adds seven more and is honest
about the five that nothing but a person enforces.

Set once in the workspace `Cargo.toml` and the two `clippy.toml` files,
inherited by every crate, and denied in CI.

### 1. A struct is built by a constructor, never by a literal

Fields are private, public structs are `#[non_exhaustive]`, and
`clippy::exhaustive_structs` catches one you forgot. Between those, the only
struct literal left is the one inside the constructor, in the module that
defines the type — which is where it has to be.

Optional fields mean a builder, and the builder comes from `bon`: its typestate
builders make a missing required field a compile error rather than a runtime
check.

**Enums are the deliberate opposite.** `clippy::exhaustive_enums` would push
them to `#[non_exhaustive]` too, which *forces* every downstream crate to write
a `_ =>` arm — destroying the one property this rewrite exists for. So:

> Structs are closed to construction. Enums stay open to exhaustive matching.

### 2. Clippy does the heavy lifting

`pedantic` + `nursery` + a curated set from `restriction`. Silence a lint with
`#[expect(..., reason = "...")]` and never `#[allow]` — an expectation that stops
being needed becomes a warning, so a silenced lint cannot outlive its reason.

| Lint | Why it is here |
|---|---|
| `wildcard_enum_match_arm` = **forbid** | `_ =>` over one of our enums is how a mode gets added without every site being updated. The lint the rewrite exists for — and forbidden, so it cannot be silenced anywhere, by anyone. |
| `exhaustive_structs` | Tenet 1, in one line. |
| `as_conversions` | `as` silently truncates, wraps and changes sign. `TryFrom` says what happens. |
| `default_numeric_fallback` | An unsuffixed literal defaults to `i32` or `f64` — a type nobody chose. |
| `string_slice` | Byte-slicing a string panics mid-character. This app handles Japanese. |
| `shadow_unrelated`, `renamed_function_params` | The cheapest ambiguities there are. |
| `unwrap_used`, `expect_used`, `panic`, `unreachable` | The Rust spellings of `except: pass`. |
| `allow_attributes`, `allow_attributes_without_reason` | Keeps the lint config itself honest. |

Two are deliberately **off**: `indexing_slicing` and `arithmetic_side_effects`.
Bounds checks and checked arithmetic are right for software parsing hostile
input; this parses its own settings file and processes audio it captured itself,
and the cost is paid on every line of DSP.

`unwrap` and `expect` are lifted inside `#[cfg(test)]` — a panic with a message
is how a test reports failure, not a mistake.

### 3. If it can be a type, it is one

A ladder, not a binary. Reach for the highest rung the value supports;
`core/src/units.rs` documents it in full and demonstrates rung 3.

| Rung | When | Example |
|---|---|---|
| **Enum** | the value space is closed and known | `TriggerMode` |
| **Struct with real fields** | the value is compound | `Hotkey { modifiers, key }`, never `"ctrl+alt+v"` |
| **Validated newtype** (`nutype`) | a genuinely open range | `BeamSize(1..=10)`, `NonZeroU64` over a `u64` that must not be zero |
| **Bare `String`** | text with no shape | a substitution pattern, a window title, the raw side of a file being parsed |

Rung 4 is where 0.7 sat for nearly everything, and it is where
`review_timeout_s = 0` came to mean "wait forever" in a setting documented to do
the opposite. `core::units::ReviewTimeout` is that bug with nowhere left to
live.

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

All installed and proven by M0. Two things that are not obvious:

- **`CUDA_TOOLKIT_ROOT_DIR` needs forward slashes.** CMake treats backslash as an
  escape character, so a Windows path dies on `P` in `Program Files` with a
  message that reads like a broken CMake module. Any build script that sets a
  CMake path variable has to normalise the separators.
- **CTranslate2 links against the static CRT.** `-C target-feature=+crt-static`,
  or a wall of `LNK2038`. A useful side effect: the shipped binary then needs no
  Visual C++ redistributable.
