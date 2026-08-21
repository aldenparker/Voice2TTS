# Working in the workspace

The 0.8 rewrite. `RUST_REWRITE.md` at the repository root says *why*; this says
*where things go* and *how we work*.

## Layout

```
crates/core     modes, settings, the speech plan, substitution rules
crates/audio    capture, playback, resampling, device enumeration
crates/models   Whisper, translation, Piper, VAD, Japanese phonemisation
crates/app      the binary: wiring, logging, command line
legacy/         the 0.7 Python app. A catalogue of features and measured
                facts -- not a specification, and not run. Deleted before
                this branch merges back.
```

0.8 is a rethink, not a port. Read `legacy/` to find out *what* the app does and
what was actually measured; treat *how* it does it as one answer among several,
and usually one shaped by what Python made easy.

`engine`, `platform` and `ui` get created when there is something to put in
them. An empty crate is a file you have to read past.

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
cargo check -p voice2tts-core -p voice2tts-audio --target x86_64-unknown-linux-gnu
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
milestone is open, and `rust.yml` marks those runs with a warning rather than
failing the branch.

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
