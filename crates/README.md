# Working in the workspace

The 0.8 rewrite. `RUST_REWRITE.md` at the repository root says *why*; this says
*where things go* and *how we work*.

## Layout

```
crates/core     modes, settings, the speech plan, substitution rules
crates/audio    capture, playback, resampling, device enumeration
crates/models   Whisper, translation, Piper, VAD, Japanese phonemisation
crates/app      the binary: wiring, logging, command line
legacy/         the 0.7 Python app. Reference and differential baseline.
                Deleted before this branch merges back.
```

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
cargo check --workspace --target x86_64-unknown-linux-gnu   # from Windows
```

Both targets are installed by `rust-toolchain.toml`, so the Linux check runs
here without a VM. It does not link, but it catches the cross-platform mistakes
that are cheap to fix on the day and expensive in month four.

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

The doc comment carries the *why*. That is the part that does not survive in
the code, and the reason 0.7's modules are readable two years on.

## Lints worth knowing

Set once in the workspace `Cargo.toml`, inherited by every crate.

| Lint | Why it is here |
|---|---|
| `clippy::wildcard_enum_match_arm` = **deny** | `_ =>` over one of our enums is how a mode gets added without every site being updated. This is the lint the rewrite exists for. |
| `unsafe_code` = deny | Per-crate `allow` with a written reason, if `audio` ever genuinely needs it. |
| `missing_docs` = warn | Every public item explains itself. |
| `clippy::unwrap_used`, `expect_used`, `panic` = warn | The Rust spellings of `except: pass`. |
| `clippy::todo` = allow | Skeletons are written before bodies here on purpose. |

`unwrap` and `expect` are allowed inside `#[cfg(test)]` — a panic with a message
is how a test reports failure, not a mistake.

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

## Still to install (Windows)

`ct2rs` compiles CTranslate2 from source, so the Phase 0 spike needs:

- **CMake** — not currently on this machine
- **Desktop development with C++** in the Visual Studio 2022 installer
- **Ninja** — optional, but a large improvement on the default generator
