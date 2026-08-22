# Roadmap

**0.8.0 — the Rust rewrite, cross-platform from the first commit.**

0.7.0 shipped and is the last Python release. What it does is the specification;
how it does it is not. `legacy/` is a catalogue of features and of things that
were actually measured — read it for both, and treat its structure as one answer
among several, usually the one Python made easiest.

`RUST_REWRITE.md` argues the case. `crates/README.md` is the working guide.
`CLAUDE.md` states the three tenets. This document says what gets built, in what
order, and how we know a milestone is done.

---

## What 0.8 is

A cross-platform Voice2TTS with the whole signal chain, both translation
methods, both recognition modes, a settings interface and a tray — on Windows
and Linux, from one binary that uses the GPU when the machine has one.

## What 0.8 is not

- **No Voice Studio.** Record, dataset, train, design, bake — ten legacy modules
  and a PyTorch subprocess. It is a second application sharing a binary, its
  Linux story is a separate problem, and gating everything else behind it would
  cost months. It returns in 0.9.
- **No migration from 0.7.** Clean break: 0.8 owns its settings and its data, and
  reads nothing 0.7 wrote. Both can be installed at once.
- **No profiles.** `auto_switch` was persisted and read by nothing, `match_apps`
  had no interface, and the whole feature was three-quarters built. If it comes
  back it comes back designed. Backlog.

---

## Architecture

The five decisions that shape everything else. Each is a departure from 0.7, and
each exists because Rust makes a different shape cheap.

### The stage graph

There is no `Pipeline` object. 0.7's was 1,316 lines owning both engines, five
threads, the state machine, hotkeys, capture, the output sink, history and the
review hook — a god object because Python makes shared mutable state free.

Instead: **each stage is a thread that exclusively owns its resource, and the
channels between them are typed.**

```
Listen ──Utterance──▶ Recognise ──Said──▶ Compose ──ToSpeak──▶ Speak
                                             │                   ▲
                                             └──▶ Review ────────┘
                                                  (only when it is on)
```

Four threads, or five when something is being checked before it is spoken.
Streaming replaces the first two with one: the growing buffer and the model
reading it are in a tight loop, and a channel between them would carry the same
audio back and forth twice a second for nothing.

Review is a **stage**, not a callback into a window, and the deadline lives in
it. 0.7 put the wait in the interface, where `review_timeout_s = 0` meant no
timeout at all and a dialogue lost behind a game held the pipeline open until
the app was killed.

What this buys, concretely:

- No locks, and no `assert self.stt is not None`. A stage cannot reach another
  stage's state because it does not have it.
- The channel element type **is** the contract. `Heard` is not `Spoken`, so the
  composer cannot hand the voice something in the wrong language.
- The 0.7 comment "only the worker thread touches the engines" becomes
  ownership, which is checked.
- A stage is testable alone: give it an input channel and read the output.

There is no supervisor, deliberately: one would have to own the channel ends,
which means the ends outlive the stage and "is this stage running" gets two
answers. Each stage carries its own restart loop (`keep_going`: build, run,
report, wait, build again), and a stage that gives up drops its outbox — which
is how everything after it learns to finish.

**Backpressure is designed per link, not assumed.** 0.7 had one bounded queue
and one unbounded one, and the reasoning lived in a comment. Each link here
states its policy in the type: the capture link drops oldest (a late window is
worse than no window), the utterance link blocks (dropping a sentence is losing
words somebody said).

### Lifecycle in the type, working state at runtime

0.7 had one `State` enum set from 18 sites across three threads, covering both
"is the app running" and "what is it doing right now", policed by a transition
table checked at runtime.

Those are two different things:

- **Lifecycle is linear**, so it is typestate. `Session` builds; `Running` has
  `speak()` and `stop()`. Submitting to a stopped session does not compile.
- **Working state genuinely varies** — idle, listening, thinking, speaking — so
  it stays a runtime enum, reported per stage on the news channel and folded
  by whoever is watching.

### `Fault` and `Advice` are different types

0.7 had `Problem { serious: bool }` and `Repair`, which was the right instinct
expressed as one type. They have different audiences and different lifetimes:

- **`Fault`** — something failed. Lives in `Result`, has a cause, is logged.
- **`Advice`** — nothing failed, but with these settings the output will be
  wrong. Produced by `plan`, rendered by the settings window, and carries where
  to go and fix it.

Merging them is why a bug report from a translating user arrived with
"voice/model language mismatch" at the top when translation was working fine.

### The platform seam

One trait per capability in `platform`, with `#[cfg]` selection at compile time —
not runtime dispatch. **Absence is in the type, not an error at runtime:**

```rust
/// `None` where the platform cannot do this at all. On Windows only the user
/// can install an audio driver; on Linux the app makes its own PipeWire node.
fn create_virtual_mic(&self) -> Option<Result<VirtualMic, Fault>>;
```

| Capability | Windows | Linux |
|---|---|---|
| Paths, autostart, single instance | Known Folders, Run key, named mutex | XDG, `.desktop`, abstract socket |
| Audio | WASAPI via cpal | PipeWire/ALSA via cpal |
| Virtual microphone | detect VB-CABLE only | **create it ourselves** |
| Global hotkeys | works | X11 works; Wayland needs a portal, and wlroots ships none |

The Wayland gap gets a product answer, not a technical one: automatic voice
detection needs no hotkey and is already a first-class mode, so on an
unsupported compositor the setup recommends it rather than offering a binding
that silently never fires.

### One binary, CUDA loaded at runtime

`ct2rs` exposes CTranslate2's `CUDA_DYNAMIC_LOADING` as the `cuda-dynamic-loading`
feature: cuBLAS and cuDNN are loaded when the binary starts rather than linked
into it. So **one build runs everywhere** — it uses the GPU where the runtime
libraries are present and falls back to CPU where they are not.

This is not novel. It is the same mechanism the `ctranslate2` Python wheel uses,
which is precisely why 0.7's "GPU pack" was 1.9 GB of NVIDIA DLLs and not a
different CTranslate2. There is no second build to make.

`ort` needs no compilation at all on this axis: its default strategy downloads
prebuilt ONNX Runtime from Microsoft, and CUDA is one of the execution providers
available that way.

How the runtime libraries reach a user is the usual platform asymmetry:

| | Windows | Linux |
|---|---|---|
| cuBLAS / cuDNN | no package manager, so the app offers to fetch them | from the distro; we document the package name |

That is the same shape as the virtual microphone — the capability differs by
platform, so the type says so rather than one side pretending.

**Build prerequisites:** CMake, a C++ toolchain, the CUDA toolkit, and
`CUDA_TOOLKIT_ROOT_DIR` set. `Jimver/cuda-toolkit` handles it in CI. Compiling
CTranslate2 with `nvcc` across SM architectures is slow — that is a caching
problem, and `cuda-small-binary` compresses the device code.

GitHub runners have no NVIDIA hardware, so **the CUDA path is compile-verified
in CI and run-verified only on real hardware.** A standing limitation, not a gap
to close.

### No add-on packs

Japanese phonemisation compiles in via `jpreprocess`, dictionary and all. That
deletes `jppack`, `probe`, `cuda` and most of `net` — and with them the entire
class of bug that produced three of the last four 0.7 reports.

---

## Milestones

Each ends with something runnable and a stated exit criterion. Tests are red
while a milestone is open; that is the specification working as intended.

### M0 — Foundations spike ✅ **DONE — 7 of 7**

Every load-bearing dependency builds and runs. Nothing found here changes the
plan; several things found here would have cost an afternoon each in a later
milestone, which is what a spike is for.

**The GPU decision is proven.** The same binary, built once with
`cuda` + `cuda-dynamic-loading`:

| | |
|---|---|
| CUDA runtime present | `CUDA ran` **and** `CPU ran`, in one process |
| CUDA runtime absent | CUDA declines (`cublas64_12.dll is not found`), CPU runs |

That is the property the whole packaging decision rests on, and it holds. One
build, one installer, no variant for the updater to track.

**Numbers, measured rather than assumed:**

| | |
|---|---|
| CTranslate2 from source, CPU | 76 s |
| CTranslate2 from source, CUDA | 10 m 43 s |
| espeak-ng from source | 48 s |
| debug binary with CUDA device code | 123 MB |

The CUDA figure is the only slow one, and only on a clean build. Risk 5 stands
but is smaller than written: cache the CMake output in CI and it is paid once.

**Findings.**

| | |
|---|---|
| **`jpreprocess` works, dictionary compiled in** | `一人で行きます` phonemises — the `人` reading ambiguity that needed 42 MB of sudachi in 0.7 and silently produced 0.0 s of audio without it. The Japanese add-on can stop existing. |
| **Translation is correct** | `"Hello, can you hear me?"` → `"Hallo, kannst du mich hören?"`, through the `en_de` pair 0.7 published. |
| **`ort` and `ct2rs` cannot both be statically linked** | `ort_sys` and `sentencepiece_sys` each embed protobuf, and `ort_sys` is `/MD` where CTranslate2 is `/MT`. **ONNX Runtime must be loaded dynamically**, which we would do anyway. |
| **CTranslate2 needs the static CRT** | `-C target-feature=+crt-static`, or a wall of `LNK2038` that reads like a catastrophe. Bonus: the shipped binary then needs no VC++ redistributable. |
| **`piper-rs` cannot load a multi-character phoneme map** | It deserialises phoneme keys as `char`, so `"aɪ"` fails at *load*. Not just Japanese — any diphthong voice. **Expect to own the Piper wrapper.** |
| **Systran models ship no `preprocessor_config.json`** | `ct2rs::Whisper::new` requires one. Either write it at download time or drive `ct2rs::sys::Whisper` with our own mel. |
| **Our translation pairs are laid out wrong for `ct2rs`** | Model in `model/`, tokenizers one level up. `Translator::new` wants them together. A publishing-side fix. |
| **Build time is a non-issue** | CTranslate2 CPU from source: **76 s**. espeak-ng: **48 s**. Risk 5 was overstated. |
| **`load-dynamic` fails by hanging** | With no library to open, the first call sits using no CPU rather than erroring. Guard on `ORT_DYLIB_PATH` before touching ort. |

**And one that cost an unnecessary install, recorded so nobody repeats it.**
The CUDA configure failed with

```
CMake Error at .../FindCUDA.cmake:930 (find_program):
  Syntax error in cmake code ... Invalid character escape '\P'.
  ...PATHS;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9;...
```

which reads like a broken CMake module and is not. **CMake treats a backslash
as an escape character**, so a Windows path handed to `CUDA_TOOLKIT_ROOT_DIR`
falls apart on `\P`. The fix is forward slashes:

```
CUDA_TOOLKIT_ROOT_DIR=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9
```

The error was identical under CMake 4.4 and 3.31, so the version was never
involved. **Any build script that sets a CMake path variable on Windows has to
normalise the separators**, and 0.8's own build will need to.



One throwaway binary that proves every load-bearing dependency, on both targets,
in CI. Nothing else starts until this passes.

- `ct2rs` transcribes a WAV with a converted Whisper model
- `ct2rs` translates a sentence through a Marian pair
- the same binary, built with `cuda` + `cuda-dynamic-loading`, **runs on a
  machine with no CUDA runtime present** and uses the GPU on one that has it
- `ort` synthesises through a Piper voice
- `ort` runs Silero and returns speech probabilities
- `jpreprocess` phonemises Japanese without a downloaded dictionary
- `cpal` opens capture and playback on Windows and Linux

**Exit:** all seven, on `x86_64-pc-windows-msvc` and `x86_64-unknown-linux-gnu`,
built in CI. The third is the one that would change a decision if it failed —
but it is a well-trodden path, not an open question, so treat a failure as a
configuration problem to solve rather than a reason to re-plan.

**Also worth settling here:** how long a clean CUDA build takes and whether the
CMake output can be cached in CI. That is the real friction on this axis.

**Prerequisites on this machine:** CMake, Ninja, the Desktop development with
C++ workload, and the CUDA toolkit. None are installed yet.

### M1 — `core` ✅ **DONE**

Everything that decides what the app will do, with no I/O and no threads.

- settings: `RawSettings` → `parse()` → `(Settings, Vec<Advice>)`
- the modes, and the translation enum whose variants carry their data
- `units`: the validated newtypes
- languages: an enum of twenty, not a string
- substitution rules, compiled and applied
- `plan::build()` — the single owner of every language question
- `Fault` and `Advice`

**Exit met.** `core` has no dependency of ours and 167 tests that need nothing
downloaded. The mode matrix covers 7,290 combinations of trigger × recognition
× translation × model kind × voice language and asserts that every serious
piece of advice names a page that fixes it.

**Found on the way:** substitutions were a fixed point and turned "20 degrees"
into "20 degrees celsius celsius celsius". One ordered pass, and the tests were
rewritten to say so. Sentence splitting mishandled `e.g.` and did not split
Japanese `。` at all.

### M2 — Offline speech ✅ **DONE**

`models` wraps the engines. No devices, no threads.

- `voice2tts transcribe in.wav` → text
- `voice2tts say "hello" --out out.wav`
- the voice catalogue and the downloadable library, verified
- tracing, to the console and a rotating file

**Exit met** on Windows. Both commands run from a clean data directory, and
`voice2tts setup` fetches what the binary cannot carry.

**Found on the way, and each cost an afternoon:**

- `piper-rs` cannot open the Japanese voice at all, so synthesis is driven
  directly — the same conclusion M0 reached about `ct2rs` and Whisper.
- espeak-ng is **not thread-safe** and its "Failed to set voice" means the data
  directory is missing `lang/`. Both now have a written answer.
- espeak cannot read kanji: 私は東京に行きます came out as "Chinese letter ha
  Chinese letter". `jpreprocess` supplies the reading, compiled in, which
  deletes 0.7's Japanese add-on and the class of bug that produced three of the
  last four reports.
- `en-gb` is not an espeak voice name. There is a base-language fallback now.

### M3 — The stage graph ✅ **DONE** ⟵ *the architectural centrepiece*

- `audio`: capture, playback, resampling, device enumeration, liveness
- the stage threads and their typed channels, with per-link backpressure
- Silero endpointing
- typestate lifecycle, working state on the event channel

**Exit met.** `voice2tts run` speaks into a chosen device; a device going away
is reported and recovered from; a stage that cannot be rebuilt says so and the
graph shuts down cleanly.

**Found on the way — three bugs only running it could find:**

- The listen loop rebuilt a 256-tap sinc resampler every 16 ms. The microphone
  reported "a buffer underrun or overrun occurred", which is a message about the
  symptom. `resample::Stream` builds it once.
- A WASAPI glitch was treated as a dead device. `is_fatal` is written as
  `!matches!(recoverable…)` because `cpal::ErrorKind` is `#[non_exhaustive]` and
  this workspace forbids the wildcard arm.
- `Sink::play` overflowed and lost 49,302 samples of a sentence. Feeding is
  paced against a deadline now.

### M4 — Translation ✅ **DONE**

- Marian chains, routing, pivots
- both methods — a downloaded chain, or the recogniser itself — driven by the
  plan, with "both at once" unrepresentable
- source and target substitution rules either side of it

**Exit met.** English → German and English → Japanese end to end, and the
missing-pair case reports both consequences rather than one.

**Found on the way:** Marian silently dropped every sentence after the first, so
the chain splits with `core::sentences` and translates one at a time. And
`ct2rs::Whisper::generate` hard-codes the `<|transcribe|>` token — the translate
task is simply unreachable through it, which is why `models::whisper` drives the
model directly.

### M5 — Streaming recognition ✅ **DONE**

LocalAgreement-2: a phrase is spoken only once two consecutive passes agree.

**Exit met on Windows**, and the numbers are in `core::streaming`. One pass over
a buffer, beam 1, each device at its own default precision:

| buffer | `base.en` CPU | `base.en` CUDA | `small` CUDA |
|---|---|---|---|
| 2 s | 349 ms | 21 ms | 46 ms |
| 10 s | 496 ms | 80 ms | 152 ms |
| 30 s | 805 ms | 212 ms | 427 ms |

On the processor, read as a line that is a fixed cost plus a marginal one:
`base.en` is ~300 ms + 17 ms per second of buffer, `small` ~1200 ms + 56 ms. The
fixed part is Whisper's own — every buffer is padded to the thirty seconds its
encoder was trained on — so **a pass over two seconds costs almost as much as a
pass over twenty**. The interval is one second rather than the half-second 0.7
used, because that is what a pass can fit inside on a machine with no card.

**0.7's GPU finding does not survive re-measurement.** It said the GPU does not
help streaming — 0.51× realtime against 0.49× — and that was a fact about
Python: with the interpreter between every decoder step, the device the
arithmetic happened on barely showed. Measured here the card is four to sixteen
times faster, and it changes *which model you can stream with*: `small` on an
RTX 5080 is three times quicker than `base.en` on sixteen processor threads.
`small` cannot stream on the processor at all and says so instead of pretending.

**The finding was not about streaming at all.** The first numbers were four to
ten times worse and nothing in the module was wrong: `ct2rs` builds CTranslate2
with no oneDNN and no OpenMP, and CTranslate2 uses four threads when nobody says
otherwise. Two feature flags and one `Config` field took thirty seconds of
buffer from 8219 ms to 959 ms. `models::threads` has the table.

### M6 — The interface ✅ **DONE**

Slint, in a crate of its own so the generated code cannot weaken the tenets
anywhere else.

- settings organised by mode: Speak, Speaking, Translation, Voice, Recognition,
  Devices, Rules, Advanced
- tray icon and menu — Slint 1.17 has `SystemTrayIcon`, so that is one platform
  crate we do not own
- type-to-speak, clipboard speak, review-before-speaking, history
- the plan rendered along the bottom of every page

**Exit met.** Every setting is reachable without editing a file, and the window
renders `Plan::facts()` — the same value the terminal prints and the bug report
carries. There is no `.en` check in the window and no second opinion about what
the app is doing.

**Found by driving it:** each field of a substitution rule builds its value from
the other three and reads them from the model, so a row that is not written back
means typing in the second box wipes out the first.

### M7 — Platform integration ✅ **DONE on Windows**

- global hotkeys: talk, clipboard and stop, as `{ modifiers, key }`
- the virtual cable: recognised by name, and **proved** by playing 997 Hz into
  it and listening for that bin on the other side
- autostart, single instance, `--hidden`
- first-run setup, in the window
- the diagnostics report

**Exit met on Windows:** a fresh data directory opens the window, says what is
missing, fetches it in one button, chooses the voice it fetched, and reaches a
plan with no problems in it. **Not verified on Linux** — see below.

**Found by building the loopback check:** the microphone in the settings on this
machine was delivering exact zeros. A quiet room never does, so `core::silence`
now says so after three seconds rather than letting the window sit there saying
"listening" while somebody talks.

**Still to do here:** creating a null sink on Linux (`pactl load-module`), and
the Wayland portal path for global shortcuts. `global-hotkey` handles X11; under
Wayland it needs the portal, and the honest fallback is to say the keys will not
work rather than to bind nothing.

### M8 — Packaging and updates ✅ **DONE, unverified**

- Windows: one Inno Setup installer, per-user, no elevation
- Linux: `.deb`, `.rpm`, AppImage. **Not Flatpak** — its sandbox fights both
  PipeWire device creation and global shortcuts
- the CUDA runtime: `voice2tts cuda --get` fetches cuBLAS from NVIDIA's own
  wheel, verified against the digest the index publishes. **Not cuDNN** — see
  below
- the updater: it **refuses** a release with no `.sha256` beside its installer,
  and never runs what it downloads
- `release.yml` gates everything on a green verify job

**The CUDA half is done and verified.** Built here against CUDA 12.9 on an
RTX 5080, and the app reaches the card: `voice2tts cuda` says the runtime
libraries opened, and 44 s of speech transcribes in 1.2 s end to end against
2.1 s on the processor. Three things were learned doing it, all of which cost
an afternoon and none of which is in anybody's documentation:

- **`CUDA_PATH` must use forward slashes** — and M0 already knew that. It is
  written twenty pages up, ending "any build script that sets a CMake path
  variable on Windows has to normalise the separators". It cost an afternoon
  again anyway, because a finding in a document is not a guard: nothing reads
  it at the moment somebody types `cargo build`. It is now in
  `crates/README.md` next to the command, which is the first place a person
  looks, and in the release workflow, which is the only place CI does.
- **The architecture list must name anything past Ampere explicitly.** That same
  legacy module's table stops at CUDA 11.1, so `Common` emits SASS to 8.6 plus
  PTX and every newer card pays a JIT. `ct2rs` turns an arch of 10.0 or above
  into an explicit `-gencode`, which is the only way to reach one.
- **cuDNN is not worth having, and the reason is not performance.** The only
  fetchable cuDNN for Windows ships headers and DLLs and no import library, so
  `CTranslate2`'s `find_library(cudnn)` cannot be satisfied without NVIDIA's
  login-gated developer archive — on every machine that builds, for ever. It
  accelerates two convolution layers in front of an encoder that is otherwise
  all attention and GEMM, and without it the card is already six times the
  processor. `crates/models/src/cuda.rs` has the full argument.

A clean CUDA build costs 12 minutes for `CTranslate2` and about 14 for the
binary, and adds 18 MB to it (157 → 175 MB).

**The rest of the exit is not met and cannot be from here.** No Inno Setup, no
Linux. The installers and the packages are written and none of them has been
executed.

### M9 — 0.8.0

Beta on real hardware, then release. What has to happen first:

1. **Linux, at all.** Nothing in 0.8 has run on it. The workspace type-checks
   for the target; that is not the same claim.
2. **The installers.** Build them, install from them on a clean VM of each
   platform, and update from one release to the next.
3. **A CUDA build on a machine that is not this one.** This one works; a card
   that is not an RTX 5080 and a driver that is not 610.47 have not been tried,
   and neither has `voice2tts cuda --get` on a machine with no toolkit — here
   cuBLAS came from the toolkit already on `PATH`, so the download path is
   written and unexercised.
4. **Speech.** Every microphone test here was typed, pasted or synthesised —
   nothing has been said into a microphone and heard come out.
5. **`legacy/` deleted**, and `RUST_REWRITE.md` folded into this document.
6. **A GitHub Pages site, last.** Polish, after everything above: one page
   that explains the program from the *user's* side — what it does, the
   cable, the first run, the settings as a person meets them — and one page
   carrying the built `cargo doc` for developers. Deployed from `main` only,
   by its own workflow, so the site never describes a branch. Until then the
   rustdoc is a CI check and nothing more: it is built under `-D warnings`
   to catch broken links and undocumented items, then thrown away, and that
   is the right amount of publishing for documentation whose readers are the
   two people writing it.

---

## Feature coverage

Every legacy module, and where it goes. Nothing is dropped silently.

| Legacy | 0.8 | Note |
|---|---|---|
| `capture`, `devices`, `output` | M3 `audio` | plus the liveness check 0.7's output never had |
| `vad` | M3 | same Silero model, same endpointing. `mute_mic_during_playback` is gone as a *setting*: half duplex is unconditional now, because turning it off is how an app talks to itself |
| `stt` | M2 `models` | outcome type, not `""` meaning four things |
| `streaming` | M5 | re-measured, not inherited |
| `translate` | M4 | same OPUS-MT models, same conversion |
| `tts` | M2 | same Piper voices |
| `voices` | M2 | catalogue and download |
| `substitutions` | M1 | both lists, either side of translation |
| `plan` | M1 | promoted: the pipeline can only start from one |
| `config`, `modes` | M1 | parse-don't-validate; own file, nothing imported |
| `pipeline` | M3 | **dissolved** into stages; there is no such object |
| `hotkey` | M7 | `{ modifiers, key }`; the Wayland portal is still to do |
| `clipboard`, `speakbox` | M6 | |
| `cable`, `loopback` | M7 | recognised by name and **proved** with a 997 Hz tone; creating one on Linux is still to do |
| `app`, `gui`, `wizard`, `theme`, `icon` | M6, M7 | Slint |
| `updater`, `net` | M8 | `net` mostly disappears with the packs |
| `diagnostics`, `logging_setup` | M7, M2 | diagnostics renders the plan |
| `paths`, `platform_win` | M3, M7 | `directories`, one trait per capability |
| `perf` | M7 | inside the bug report |
| `jppack`, `probe`, `cuda` | **gone** | Japanese compiles in; nothing to prove at runtime |
| `gpupack` | M8, much smaller | CUDA is compiled in and loaded at runtime; `models::cuda` asks the loader rather than looking for files |
| `profiles` | **backlog** | three-quarters built in 0.7; comes back designed or not at all |
| `recorder`, `dataset`, `prompts`, `training`, `checkpoints`, `studioui`, `studiopack` | **0.9** | the Voice Studio |
| `designer`, `dsp`, `v2tvoice` | **0.9** | voice design; depends on the Studio's model handling |

---

## Risks, and what happened to each

1. **`ort` is a release candidate.** Still true, still behind the `models`
   crate. It has caused nothing.
2. **M6 never ends.** It did not. Slint's `SystemTrayIcon` (1.17) removed a
   whole platform crate, and the window is one file of markup plus a shell that
   only renders. The thing that made it tractable was having nothing to decide
   in it.
3. **Two Linux audio stacks.** Untouched: no Linux run has happened. `cpal`
   picks the stack; `core::cable` recognises a null sink by name; creating one
   is not written.
4. **Wayland push-to-talk is unsolvable on wlroots.** Unchanged, and now the
   only known hole in M7. `global-hotkey` covers X11; the portal path is not
   written and the fallback must *say* the keys will not work.
5. **CUDA build time.** Measured: 12 minutes for `CTranslate2` and 14 for the
   binary, from clean, with oneDNN in the same build. Real but bounded, and it
   is paid by the release workflow rather than by every push — `rust.yml`
   deliberately builds without the feature, because no GitHub runner has an
   NVIDIA card to run the result on anyway.
6. **A substituted dependency is subtly worse.** This is the one that bit, and
   not in the place expected. `rubato` and `cpal` were fine. `ct2rs` was not:
   it builds CTranslate2 with no oneDNN and no OpenMP, which made recognition
   four to ten times slower than the Python it replaces — and nothing said so,
   because a slow answer is still an answer. Two feature flags fixed it. The
   lesson is the one M0 was for: **measure the substitute, do not assume the
   wrapper ships the same build the original did.**

### New, found this pass

7. **A binary of 156 MB.** One file, statically linked: CTranslate2, oneDNN,
   espeak-ng, a 50 MB Japanese dictionary and a GUI toolkit. Stripping symbols
   changes nothing — it is what is in it, not what describes it. That is the
   one-binary decision showing up on the disk, and it is the trade that deletes
   0.7's five add-on packs. Worth a decision before release rather than a
   surprise after one.
8. **Nothing has been said into a microphone.** Every end-to-end test in this
   pass was typed, pasted or synthesised. The path from a real voice to a real
   virtual cable is the one thing 0.8 has never done.

---

## After 0.8

- **0.9 — Voice Studio.** Record, dataset, train, design, bake. The trainer stays
  Python out of process, with a typed protocol instead of parsed stdout.
- **Backlog.** Code signing. Multilingual recognition beyond the English models.
  Sentence-level pipelining. Profiles, if they come back designed. Semantic
  voice axes. Localisation, which is worth little before multilingual
  recognition.
- **Deliberately not doing.** A soundboard — plenty of apps do it, and it pulls
  the product away from being a voice.
