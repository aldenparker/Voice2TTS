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
Capture ──Window──▶ Segmenter ──Utterance──▶ Recogniser ──Heard──▶
                                                   │
    Composer ◀────────────────────────────────────┘
       │ substitutions, translation, review
       ▼
   Spoken ──▶ Synth ──Pcm──▶ Sink ──▶ devices
```

What this buys, concretely:

- No locks, and no `assert self.stt is not None`. A stage cannot reach another
  stage's state because it does not have it.
- The channel element type **is** the contract. `Heard` is not `Spoken`, so the
  composer cannot hand the voice something in the wrong language.
- The 0.7 comment "only the worker thread touches the engines" becomes
  ownership, which is checked.
- A stage is testable alone: give it an input channel and read the output.

A supervisor owns only the channel ends and the thread handles. It restarts a
stage that dies and reports one that stops.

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
  it stays a runtime enum, owned by the supervisor and published to observers.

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

### M1 — `core`

Everything that decides what the app will do, with no I/O and no threads.

- settings: `RawConfig` → `parse()` → `(Config, Vec<Advice>)`
- the modes, finished, and the translation enum whose variants carry their data
- `units`: the validated newtypes, extended as the domain needs them
- languages: an enum of what we support, not a string
- substitution rules, compiled and applied
- `plan::build()` — the single owner of every language question
- `Fault` and `Advice`

**Exit:** `cargo test -p voice2tts-core` green, and a mode-matrix test over every
combination of trigger × recognition × translation × model kind × voice language
asserting the plan is coherent, every serious advice names a place to fix it,
and no combination produces wrong output quietly. That test is the 0.7 asset
worth porting first; it caught three shipped bugs.

### M2 — Offline speech

`models` wraps the engines. No devices, no threads.

- `voice2tts transcribe in.wav` → text
- `voice2tts say "hello" --out out.wav`
- voice catalogue: what is installed, what is available, download and verify
- tracing set up, to console and a rotating file

**Exit:** both commands work on both platforms from a clean data directory.

### M3 — The stage graph ⟵ **the architectural centrepiece**

- `audio`: capture, playback, resampling, device enumeration, liveness
- the stage threads and their typed channels, with per-link backpressure
- Silero endpointing
- the supervisor, typestate lifecycle, working-state enum

**Exit:** `voice2tts run --headless` speaks into a chosen output device on both
platforms; unplugging a device is noticed and reported; killing a stage is
recovered from.

### M4 — Translation

- Marian chains, routing, pivots
- both methods — a downloaded chain, or the recogniser itself — driven by the
  plan, with the "both at once" state unrepresentable
- source and target substitution rules either side of it

**Exit:** English → German and English → Japanese end to end, and the mode
matrix extended to cover the routes.

### M5 — Streaming recognition

The second recognition mode: recognise while someone is still talking.
LocalAgreement-2 — a phrase is spoken only once two consecutive passes agree.

Re-measure rather than inherit: 0.7 found 0.5 s intervals, ~0.5× realtime cost,
and no GPU benefit. Those were measured against Python's overhead.

**Exit:** measured latency and CPU on both platforms, written down; degrades to
sentence mode under load and says so.

### M6 — The interface

Slint. Chosen over Iced despite Iced's better architecture, because IME has to
work — an app whose flagship feature is Japanese cannot ship a text box that
cannot accept Japanese.

- settings, organised by mode rather than by module
- tray icon and menu
- type-to-speak, clipboard speak, review-before-speaking
- history
- the plan rendered here, in the settings window, and in the bug report from one
  source

**Exit:** every setting reachable without editing a file; the settings window
and the log agree about the plan because they render the same value.

### M7 — Platform integration

- global hotkeys, including the Wayland portal path and its honest fallback
- virtual microphone: detect on Windows, create on Linux
- autostart, single instance, DPI
- first-run setup
- the diagnostics report

**Exit:** a fresh user on either platform reaches working speech without reading
documentation.

### M8 — Packaging and updates

- Windows: Inno Setup. One installer — there is no CPU/CUDA variant to pick.
- Linux: `.deb`, `.rpm`, AppImage. **Not Flatpak** — its sandbox fights both
  PipeWire device creation and global shortcuts.
- the CUDA runtime libraries: an in-app fetch on Windows, documented distro
  packages on Linux
- the updater
- release workflow gating on the full test suite

**Exit:** a clean VM of each platform installs, runs, and updates — and a
Windows VM with no CUDA anywhere runs on CPU without complaint.

### M9 — 0.8.0

Beta on real hardware, then release.

---

## Feature coverage

Every legacy module, and where it goes. Nothing is dropped silently.

| Legacy | 0.8 | Note |
|---|---|---|
| `capture`, `devices`, `output` | M3 `audio` | plus the liveness check 0.7's output never had |
| `vad` | M3 | same Silero model, same endpointing |
| `stt` | M2 `models` | outcome type, not `""` meaning four things |
| `streaming` | M5 | re-measured, not inherited |
| `translate` | M4 | same OPUS-MT models, same conversion |
| `tts` | M2 | same Piper voices |
| `voices` | M2 | catalogue and download |
| `substitutions` | M1 | both lists, either side of translation |
| `plan` | M1 | promoted: the pipeline can only start from one |
| `config`, `modes` | M1 | parse-don't-validate; own file, nothing imported |
| `pipeline` | M3 | **dissolved** into stages; there is no such object |
| `hotkey` | M7 | plus the Wayland portal |
| `clipboard`, `speakbox` | M6 | |
| `cable`, `loopback` | M7 | asymmetric: create on Linux, detect on Windows |
| `app`, `gui`, `wizard`, `theme`, `icon` | M6, M7 | Slint |
| `updater`, `net` | M8 | `net` mostly disappears with the packs |
| `diagnostics`, `logging_setup` | M7, M2 | diagnostics renders the plan |
| `paths`, `platform_win` | M3, M7 | `directories`, one trait per capability |
| `perf` | M7 | inside diagnostics |
| `jppack`, `probe`, `cuda` | **gone** | Japanese compiles in; nothing to prove at runtime |
| `gpupack` | M8, much smaller | CUDA is compiled in and loaded at runtime; only the NVIDIA runtime libraries are fetched, and only on Windows |
| `profiles` | **backlog** | three-quarters built in 0.7; comes back designed or not at all |
| `recorder`, `dataset`, `prompts`, `training`, `checkpoints`, `studioui`, `studiopack` | **0.9** | the Voice Studio |
| `designer`, `dsp`, `v2tvoice` | **0.9** | voice design; depends on the Studio's model handling |

---

## Risks

1. **`ort` is a release candidate.** 2.0 has been in RC a long while and is what
   everyone uses, but a pre-release is a load-bearing dependency for synthesis
   and voice detection both. Mitigation: it sits behind the `models` crate, so
   a change lands in one place.
2. **M6 never ends.** GUI work always overruns and Slint is unfamiliar.
   Mitigation: M3 ships a usable headless binary, so a stalled interface still
   leaves something that works.
3. **Two Linux audio stacks.** PipeWire is the future, PulseAudio and bare ALSA
   are the present. Target PipeWire, degrade to Pulse, document that bare ALSA
   gets no virtual mic.
4. **Wayland push-to-talk is unsolvable on wlroots.** Product answer, above.
5. **CUDA build time.** Compiling CTranslate2 with `nvcc` across SM
   architectures is slow, and it is on the critical path of every clean build.
   Mitigation: cache the CMake output in CI, `cuda-small-binary`, and measure it
   at M0 so the number is known rather than discovered.
6. **A substituted dependency is subtly worse** — `cpal` device enumeration,
   `rubato` resampling. Mitigation: measure at M3 and M5 rather than assuming
   0.7's numbers carry.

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
