# Voice2TTS

Speak → recognise → optionally translate → synthesise → play into a virtual
microphone. 0.8 is a Rust rewrite of the shipped 0.7 Python app.

**Alden is the main developer. You are the copilot.** Every design decision goes
through him. Do not decide something on his behalf and mention it afterwards —
ask, or propose and wait.

## Layout

- `crates/` — the 0.8 Rust workspace. `core`, `audio`, `models`, `app`.
- `legacy/` — the 0.7 Python app. **A catalogue of features and of hard-won
  facts, not a specification.** Read it to find out *what* the app does and what
  was measured; do not treat *how* it does it as settled, and do not run it.
  0.8 is a rethink, not a port. Deleted before this branch merges.
- `RUST_REWRITE.md` — why the rewrite, and its risks.
- `crates/README.md` — the working guide, in prose.

**The one layering rule: `core` depends on nothing of ours.** Not `audio`, not
`models`, ever. That is why they are separate crates — a module boundary is
enforced by review, a crate boundary by the compiler. If something in `core`
seems to need a model or a device, take the answer as an argument instead.

## The three tenets

Enforced in `Cargo.toml` under `[workspace.lints]`. If you find yourself wanting
to relax one, raise it rather than adding an `#[expect]`.

### 1. No raw struct initialisation

A struct is built by a constructor, never by a literal.

- Fields are private. Public structs are `#[non_exhaustive]`.
- One obvious constructor is `new`. Several meaningfully different ones get
  meaningful names (`from_file`, `for_device`).
- Optional fields mean a builder. Use `bon` — its typestate builders make a
  missing required field a compile error.
- The only struct literal in the codebase is the one inside the constructor, in
  the module that defines the type.

Enums are the deliberate opposite: they stay **exhaustive**, never
`#[non_exhaustive]`, so `clippy::wildcard_enum_match_arm` can do its job and
adding a variant breaks the build at every site that ignores it.

### 2. Clippy keeps us honest

`pedantic` + `nursery` + a curated `restriction` set, and CI runs `-D warnings`.

- Silence a lint with `#[expect(..., reason = "...")]`, never `#[allow]`. An
  expectation that stops being needed becomes a warning; an allow rots.
- `indexing_slicing` and `arithmetic_side_effects` are deliberately off. This is
  not security software and the cost is paid on every line of DSP.
- A new stable toolchain can add a `nursery` lint and turn CI red on a commit
  that changed nothing. Allow the new lint with a reason; do not drop the group.

### 3. Ambiguity is the enemy

If it can be a type, it is one. That is a ladder — reach for the highest rung
the value supports. `crates/core/src/units.rs` documents it and shows rung 3.

1. **An enum** when the value space is closed and known.
2. **A struct with real fields** when the value is compound. A hotkey is
   `{ modifiers, key }`, not `"ctrl+alt+v"`.
3. **A validated newtype** (`nutype`) when the space is a genuinely open range.
   `NonZeroU64` over `u64` that must not be zero, always.
4. **A bare `String`** only for text with no shape: something a user typed,
   something on its way to a screen, the raw side of a file being parsed.

Rung 4 is where 0.7 sat for nearly everything.

## How work arrives

Alden writes the bodies. You write **types, signatures, doc comments and failing
tests**, with `todo!()` where the body goes:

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
a green test is a lie. `cargo test` is **expected to fail** while a milestone is
open. Doc comments carry the *why* — that is the part that does not survive in
the code, and the reason 0.7's modules are still readable.

## Commands

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --target x86_64-unknown-linux-gnu   # from Windows
```

Cargo is at `~/.cargo/bin` and may not be on PATH. `target/` must live outside
OneDrive — set `CARGO_TARGET_DIR`.

## Conventions that have already cost something

- **Never test against what this machine happens to have.** Four checks passed
  locally and failed in CI in 0.7 because they quietly needed a downloaded
  model. If a test needs a resource, it stages one or pretends.
- **A query must not have side effects.** 0.7's `status()` imported a module to
  check it worked, which locked its files and made the add-on unrepairable.
- **Report, do not swallow.** Prefer an outcome type over an empty value that
  means four different things.
