# Principles

The rules 0.8 is built to, and — for each one — **what actually stops you
breaking it**. That second half is the point of this document. A principle
nobody can violate is worth more than a principle everybody agrees with, and
knowing which is which is worth more than either.

Every rule below carries a tier:

| Tier | Meaning |
|---|---|
| **compiler** | It does not build. No override exists. |
| **lint** | It does not pass CI. Overridable only with `#[expect(..., reason = "...")]`, which expires when it stops being needed. |
| **test** | It fails a test. |
| **review** | Nothing but a person. Written here because pretending otherwise is worse. |

---

## 1. A struct is built by a constructor, never by a literal

**Tier: compiler (across crates), review (inside the defining module).**

- Fields are private. Public structs are `#[non_exhaustive]`.
- One obvious constructor is `new`. Several meaningfully different ones get
  meaningful names — `Advice::note` and `Advice::serious`, not `Advice::new`
  with a severity argument.
- Optional fields mean a builder, and the builder comes from `bon`, whose
  typestate makes a missing required field a compile error.
- The only struct literal in the codebase is the one inside the constructor, in
  the module that defines the type. Nothing can enforce that last part; it is
  also the one place it is *supposed* to happen.

`clippy::exhaustive_structs` catches a public struct that forgot
`#[non_exhaustive]`. `clippy::partial_pub_fields` catches the half-open case.

### Enums are the deliberate opposite

They stay **exhaustive** — never `#[non_exhaustive]` — so
`clippy::wildcard_enum_match_arm` can do its job and adding a variant breaks the
build at every site that ignores it.

> Structs are closed to construction. Enums stay open to exhaustive matching.

`exhaustive_enums` is explicitly allowed for this reason: it would push enums to
`#[non_exhaustive]`, which *forces* every downstream crate to write `_ =>` and
destroys the one property the rewrite exists for.

That covers fault enums too, deliberately. Adding a failure variant breaking
every match site is the wanted property — each caller has to decide what the
new failure means for it, which is exactly the decision `_ =>` exists to
avoid. (Twenty-two enums briefly wore the attribute anyway, and the one place
it bit — a helper method invented purely because a caller could not match —
is why they no longer do.)

---

## 2. Clippy keeps us honest

**Tier: lint.**

`pedantic` + `nursery` + a curated `restriction` set, and CI runs `-D warnings`.

- Silence a lint with `#[expect(..., reason = "...")]`, never `#[allow]`.
  `clippy::allow_attributes` enforces the first half and
  `allow_attributes_without_reason` the second. An expectation that stops being
  needed becomes a warning, so a silenced lint cannot outlive its excuse.
- `indexing_slicing` and `arithmetic_side_effects` are deliberately **off**.
  This is not security software; the cost is paid on every line of DSP and buys
  very little here. `overflow-checks` in release is the safety net instead.
- A new stable toolchain can add a `nursery` lint and turn CI red on a commit
  that changed nothing. Allow the new lint with a reason; do not drop the group.

**Forbidden outright** — `forbid` has no exception mechanism anywhere, ever:

| Lint | Why absolute |
|---|---|
| `unsafe_code` (in `core`) | Pure logic, no FFI, no hot loop. There is no legitimate use, now or later. `audio` keeps `deny` so a real-time buffer can make a written exception. |
| `clippy::wildcard_enum_match_arm` | The bug class the rewrite exists for. Nobody should be able to silence it locally at 2am to get a build through. |

`unwrap_used`, `expect_used` and `panic` are **denied, not forbidden**.
`forbid` cannot be excepted in `#[cfg(test)]`, and an `unwrap` in a test has no
bearing on how the app behaves — forbidding it there would cost ceremony
forever and buy nothing.

---

## 3. If it can be a type, it is one

**Tier: lint (partial) + review.**

A ladder, not a binary. Reach for the highest rung the value supports.

| Rung | When | Example |
|---|---|---|
| **Enum** | the value space is closed and known | `Language`, `TriggerMode` |
| **Struct with real fields** | the value is compound | `Hotkey { modifiers, key }`, never `"ctrl+alt+v"` |
| **Validated newtype** (`nutype`) | a genuinely open range | `BeamSize(1..=10)`, `NonZeroU64` over a `u64` that must not be zero |
| **Bare `String`** | text with no shape | a substitution pattern, a window title, the raw side of a file being parsed |

Strings are for display and for parsing files. Everything else earns a type.

**Enforced where it can be:** `as_conversions` (an `as` cast silently truncates,
wraps and changes sign — `TryFrom` says what happens), `default_numeric_fallback`
(an unsuffixed literal is `i32` or `f64`, a type nobody chose), `string_slice`
(byte-slicing panics mid-character, and this app handles Japanese),
`shadow_unrelated`, `renamed_function_params`, `impl_trait_in_params`.

Nothing can force a newtype where a primitive would compile. That part is review.

---

## 4. A boolean parameter is a missing enum

**Tier: lint.** `max-fn-params-bools = 1`, `max-struct-bools = 1`.

`whisper.generate(&samples, Some("en"), false, &options)` is real code, and the
`false` means `timestamp`. One well-named bool at a call site is usually still
readable; two never are.

---

## 5. A query changes nothing

**Tier: lint (in `core`) + review (elsewhere).**

`&self` already says this, unless somebody reaches for interior mutability — so
`core` bans `Cell`, `RefCell`, `UnsafeCell`, `Mutex` and `RwLock` outright.

The scar: 0.7's `jppack.status()` imported the phonemizer to prove it worked.
Importing loads a DLL, Windows will not let anything overwrite a loaded DLL, and
so **merely opening the settings window made the add-on impossible to repair or
remove**. Every retry failed on its first package. A query that changes what the
app is allowed to do next is not a query.

---

## 6. `core` is a pure function of its inputs

**Tier: lint.**

No clock, no filesystem, no environment, no randomness. `core`'s own
`clippy.toml` bans `Instant::now`, `SystemTime::now`, `env::var`, `std::fs` and
friends. Time and randomness arrive as arguments.

This is *"never test against what this machine happens to have"* made structural.
In 0.7 the plan module imported the translation catalogue to work out a language
route, which meant the tests for "which voice is right for this output" quietly
needed a model on disk — four of them passed locally and failed in CI.

The crate graph stops `core` importing our other crates. It does not stop `core`
opening a file, because `std` is always in scope. This closes that.

---

## 7. Nothing is silently dropped

**Tier: compiler (partial) + lint.**

`Advice` is `#[must_use]` as a *type*, so ignoring it warns everywhere, forever.
`unused_must_use` is denied. `unwrap_in_result`, `try_err`,
`missing_assert_message` cover the rest.

0.7 shipped roughly forty places that failed and said nothing, because
`except: pass` and `return ""` are one keystroke each.

---

## 8. Degrade, never collapse

**Tier: review, with lint support.**

> If something is wrong and recoverable — recover, and log loudly.
> If it is not recoverable — fail with an error that names the problem, and
> leave an obvious path to a bug report.

The panic lints give this teeth: real code cannot `unwrap`, `expect` or `panic!`
without writing down why. The rest is design, and it is worth stating because
0.7's two worst bugs were both failures of it:

- Repeated VAD failures announced "switching to push-to-talk" and never bound
  the key. In `vad` mode the key had never been bound, so **the app went deaf**
  while still reporting itself ready. It degraded into silence and said the
  opposite.
- A crashing review hook **spoke the unreviewed text**, while a timed-out one
  discarded it. Two paths through one feature, opposite outcomes, in the feature
  whose entire purpose is that nothing unreviewed is spoken.

Recovery is not the same as carrying on. Carrying on quietly is the bug.

---

## 9. Illegal states are unrepresentable

**Tier: compiler.**

Where a combination cannot be legal, it should not be constructible. Variants
carry their own data:

```rust
enum Translation {
    Off,
    Models { source: Language, target: Language },
    Recogniser { source: Language },   // English only -- no target to ignore
}
```

0.7 needed an enum plus three loose fields plus a comment to approximate this,
and a config could still ask Whisper to translate to English *and* a model chain
to translate that again.

---

## 10. Parse once, at the edge

**Tier: compiler.**

Two types: a `Raw*` that mirrors the file, and a checked one whose only
constructor is `parse`. Downstream code never re-checks anything because there
is no path by which an unchecked value exists.

`parse` returns `(Checked, Vec<Advice>)` — it repairs, and it says what it
repaired. In `core` it *cannot* log and forget, because principle 6 leaves it
nowhere to log to. The constraint does the design work.

---

## 11. One version of every dependency that matters

**Tier: CI.** `cargo deny check bans`, against the named list in `deny.toml`.

Two versions of one crate are two incompatible types with the same name, and the
error says "trait not satisfied" rather than "you have two ndarrays". That cost
an hour in the M0 spike.

Named list, not a blanket rule: the lock carries dozens of transitive
duplicates that cost nothing (two `syn`s in build scripts), and a check that
is always red is a check nobody reads. `deny.toml` bans a second copy of the
crates where types cross a boundary, with the reason beside each entry.

---

## Rules nothing enforces

Written down because pretending a lint covers them is worse than admitting it
does not.

- **An error names what the user can do**, not only what the code was doing when
  it stopped. `missing_docs` checks presence; nothing checks quality.
- **Doc comments carry the *why*.** The reason behind a decision does not
  survive in the code, and it is why 0.7's modules are still readable.
- **A `Raw*` type is never used to run anything.** The compiler stops you
  *constructing* the checked type wrongly; it does not stop you passing the raw
  one around.
- **The real-time audio callback allocates nothing**, takes no lock, and logs
  nothing. A test-time allocator could check this; until it bites, it is review.
- **No test depends on what this machine has downloaded.** Principle 6 makes
  this structural for `core`. For `audio` and `models` it is a promise.

When one of these bites, it graduates: it gets a test, a lint, or an `xtask`.
Not before — a linter written for a hypothetical is a linter nobody trusts.
