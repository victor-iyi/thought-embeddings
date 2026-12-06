# Models, training and runs

How a model is built, trained, kept on disk, moved between formats and watched. Everything here reads
[views](evaluation.md) of [THE-IR](data.md) and names no dataset.

**Status.** The crates on this page (`the-compute`, `the-kernels`, `the-formats`, `the-hub`, `the-nn`, `the-text`,
`the-runs`, `the-train`, `the-dash`) are implemented and tested, but none has passed its phase
[gate](glossary.md#gate) yet. What has been exercised end to end is the synthetic
[demo workspace](glossary.md#demo-workspace), so this page quotes no training or retrieval result. The `demo`
commands below run inside it: [First run](guide.md#first-run) makes one.

## The model

![The thought encoder as a schematic: per tile, a window of EEG to a word vector; per step, a reading to one
sentence vector](img/models-encoder.svg)

The [thought encoder](glossary.md#thought-encoder) (`crates/the-nn/src/encoder/mod.rs`, `Encoder`) turns the EEG of one
reading into one vector. It reads one window per fixated word. A window that is too long is refused and counted,
never cut.

![How a montage becomes spatial filters](img/models-montage.svg)

The encoder never sees a channel index. Its filters are made from where each electrode sits, so a new cap replaces
only the fixed basis and one set of weights runs on any montage
([montage agnosticism](glossary.md#montage-agnosticism)).

| Model | What it is | Trained? |
| --- | --- | --- |
| thought encoder (`model.kind = "encoder"`) | windows of their own length, any montage | yes |
| [windowed model](glossary.md#windowed-model) (`"windowed"`) | one fixed window per word slot, tied to one cap | yes |
| text model, named in `models/registry.toml` | a text -> its unit-length [text target](glossary.md#text-target) | no |

The head maps into the frozen text model's width, so brain vectors and text targets share one space. Targets are built
once per dataset and model, and a run finds them by key.

```sh
cargo run -p the-nn --example encoder_shapes     # the shape after every stage
cargo run -p the-nn --example cost               # parameters and multiply-adds, from closed forms
the models targets --dataset D --model M         # build, or find, the text targets
```

## What training optimises

![A reading is pulled to its own text and pushed from texts of about its length](img/training-objective.svg)

The loss is a symmetric InfoNCE (`crates/the-train/src/objective/mod.rs`, `Objective`). It scores both sides as unit
vectors, so a score is an angle. The positives of a reading are the readings of the same text in its batch. Its
negatives are the other texts within `loss.band` words of its length and, by default, in its task. Without the band a
model could score by telling long sentences from short ones.

## A recipe

![The slots of a recipe: keyed slots, keyed plain fields, and the unkeyed exec table](img/training-slots.svg)

A [recipe](glossary.md#training-recipe) is one TOML file read into one typed value
(`crates/the-train/src/recipe/mod.rs`, `Recipe`). Each [slot](glossary.md#slot-recipe) holds one
[part](glossary.md#training-part): a `kind` and that kind's fields. A table left out takes its defaults; an unknown
field is a parse error. A kind a slot does not have is refused, and the error lists the kinds it has. A part states the dataset [capabilities](glossary.md#capability) it needs, so a recipe is
refused before anything trains when the built dataset lacks one.

The `[exec]` table says how to run, never what: `slots` is how many runs a device trains at once. With
`slots = "auto"`, the default, a worker trains one run, reads the device memory it took, and adds as many slots as
fit, up to `MAX_AUTO_SLOTS` (`crates/the-train/src/recipe/exec.rs`); Flex keeps one. `masks = "auto"` draws dropout
masks on a GPU, and on the host on Flex: the same bits either way. Each slot hands a trained run to its
[tail](glossary.md#tail): a thread of its own that the slot does not wait for, or the slot itself when overlap is off.

![What moves a run key, and what does not](img/training-keys.svg)

The [run key](glossary.md#run-key) is taken on the typed value, so table order and written-out defaults change
nothing, and `[exec]` (device, feed, checkpoint cadence) is never keyed.

```sh
the parts ls                         # every part: slot, kind, version, what it needs
the parts show model.encoder         # one part's fields and defaults
the train run --recipe FILE --scratch ... --set loss.band=2   # change one field; a catalogue run takes only exec.*
cargo run -p the-train --features testing --example swap_a_part   # which keys move, one change at a time
```

Only experiments in `experiments/catalog.toml` are run; an arm there is the base recipe with a `set` of dotted paths.
A recipe outside it runs only with `--scratch`, and its card and every number made from it are marked as a
[scratch recipe](glossary.md#scratch-recipe) run.

## Who may read which subject

![Held-out units are refused by the TrainFrame and wait for a finished run](img/training-guard.svg)

The [held-out subject](glossary.md#held-out-subject) is kept out by type, not by care
(`crates/the-train/src/guard/mod.rs`). The sampler, the feed and [model selection](glossary.md#model-selection) take
a `TrainFrame`: it lists only train and validation units and gives a held-out unit no epochs. The fit is the view's
and states its own basis (`crates/the-train/src/contrastive/score.rs`): a z-score on the train split, or, with
`[fit] kind = "euclidean"`, enrollment that reads the held-out subject's calibration units. In a matrix, the held-out
evaluation starts once the record is published. The slot embeds the held-out readings on its device, and its tail
scores them (`crates/the-train/src/matrix/work/run.rs`). A single run (`the train run`, `resume`) does both in the
host, after it finishes.

- **Selection** scores validation subjects (named training subjects) through Verdict. A tie keeps the earlier state.
- **The held-out report** is made once, after the record, with the selected weights. It is Verdict's own scorecard:
  every number with its [gallery](glossary.md#gallery), [basis](glossary.md#basis),
  [chance level](glossary.md#chance-level) and [floors](glossary.md#floor) ([Evaluation](evaluation.md)).
- A held-out number never appears in a run's event stream or on a curve.

## The life of a run

![The life of a run, from its start to its record and held-out report](img/training-lifecycle.svg)

A [plan](glossary.md#plan) expands one experiment on one dataset under one protocol into `arms x folds x seeds` runs
and builds, or finds, every shared input first. Every start of a run is an [attempt](glossary.md#attempt): a finished
run is a store hit and nothing trains; a run another process holds is busy. Otherwise the attempt reconciles the
chain, restores the newest [state](glossary.md#state) that verifies and joins after its head
(`crates/the-train/src/lifecycle/mod.rs`). It trains in slices of at most 250 ms (`SLICE`), so a pause or a stop is
answered within one slice. At the end it publishes the end state with the best riding along, freezes selection,
publishes the record and moves the pins; the held-out report comes after.

```sh
the train matrix demo --dataset demo --devices flex   # every run of the plan, one worker per device
the runs summary --plan PLAN --label text             # Verdict's per-arm summary over folds
```

Planning, running, pausing and resuming one run are in [First run](guide.md#first-run).

| Word | What happens | What it costs |
| --- | --- | --- |
| pause | finish the update, publish a state, [park](glossary.md#parked) with the device memory | nothing |
| stop | finish the update, publish a state, leave | a reload on the next attempt |
| crash | the lock is free and the run is [stale](glossary.md#stale-run) | the updates since the last state |

Everything random is a pure function of integers a state already holds, so a resumed run draws the same batches and
masks. On Flex a paused and resumed run ends on the same weights as an uninterrupted one
(`cargo run -p the-train --features testing --example pause_resume`); no GPU backend carries that promise today.

## A run on disk

![What a run is on disk: a live folder, and a chain of artifacts in the store](img/runs-on-disk.svg)

A run lives in two places (`crates/the-runs`). The live folder exists only while a trainer lives: the lock, the
attempt's `open.json`, the `status.json` heartbeat, `control.json` requests and the open journal stretch. Everything
else is a store artifact found by key, and [pins](glossary.md#pin) name the newest of each.

| Thing | What it is |
| --- | --- |
| [journal](glossary.md#journal) | the run's events since the last segment, one JSON line each |
| [segment](glossary.md#segment-run) | closes a journal stretch, names a state and the segment before it; they form the [chain](glossary.md#chain), walked by key alone |
| [bill of inputs](glossary.md#bill-of-inputs) | every artifact the run reads |
| [record](glossary.md#record) | the finished run: its card and the selected weights |
| [report](glossary.md#report) | the held-out evaluation, made once |

![A run through a pause, a crash and a resume](img/runs-pause-resume.svg)

Redone work is kept and marked as [lost work](glossary.md#lost-work), never removed: the next attempt's first segment
holds the old tail as `lost/attempt-N.jsonl.zst`. One reader, `RunReader`
(`crates/the-runs/src/reader/mod.rs`), serves the command line, the dashboard, the exports and Python, so they cannot
disagree about a run. Nothing is deleted when a run ends: `the runs rm` forgets its pins, and only a
[collection](glossary.md#gc) removes artifacts.

```sh
the runs events RUN --kinds scalars,score --follow  # the log, live
the runs verify RUN                                 # every link, every state's hash, the held-out guard
cargo run -p the-runs --example read_events         # a crash, a resume and the lines marked lost
```

## Compute

![How a batch reaches the device: plan, worker, ring, device thread](img/compute-feed.svg)

`the-compute` is the only crate that names a backend (`crates/the-compute/src/device/mod.rs`, `Compute::resolve`).
Nothing falls back to the CPU silently: a backend that is not compiled in is an error naming the cargo feature.

| Device name | Means |
| --- | --- |
| `flex` | the pure-Rust CPU backend; always built; the only one CI runs |
| `metal` | Apple GPUs; built into the Python package on macOS, behind the cargo feature `metal` elsewhere; run on the development laptop |
| `cuda`, `vulkan` | built into the Python package on Linux and Windows, behind a feature of that name for the binary (`cuda:1` picks an index); compiled, never run here |
| `rocm` | behind the cargo feature `rocm`, in no default build |
| `auto` (the default; or `THE_DEVICE`) | the first compiled-in backend that opens a device, Flex last |

The feed (`crates/the-train/src/feed/mod.rs`) packs batches off the device thread, as the figure shows. Its ring
holds `prefetch + 2` reused slots (`exec.prefetch`, default 2), so a slow device makes the worker wait; host memory
does not grow. In resident mode the samples stay on the device in an arena, and a step carries only each window's
start and length. Ragged windows are rounded up into a few fixed shapes, because a GPU kernel is compiled per shape.
Only `f32` runs today.

```sh
the devices ls                                 # backends compiled in, and each device
the devices warm EXPERIMENT --dataset DATASET  # compile every shape of a run before it starts
cargo run -p the-compute --example devices
```

## Weights and the model hub

| Use | Container |
| --- | --- |
| resume a run | `.bpk` only |
| share weights, with or without the optimiser state | safetensors |
| hand a state dict to PyTorch (no pickled code, no optimiser) | `.pt` |
| run the thought encoder elsewhere (inference only, fit and montage baked in) | ONNX, write only |

```sh
the weights formats                             # what each container reads, writes and carries
the weights inspect FILE                        # header only; loads no tensor
the weights export RUN --format F --out PATH    # a finished run's weights
cargo run -p the-nn --example weight_formats    # every container gives one weights digest
```

Text models enter as pinned files from the Hugging Face Hub (`the-hub`). Only `models/registry.toml` names a model,
always by commit, with a licence. Nothing downloads by itself: a run missing a model's files stops and names the
`the models fetch` command (or the dashboard's Download). A file with no recorded SHA-256 is refused before any request.

## The dashboard

![The pages of the dashboard and how one opens another](img/dashboard-pages.svg)

The dashboard ships inside the `the` binary (`crates/the-dash`): no build step, no download. It reads the store
through the same reader as the command line. With control on (the default on loopback) it also starts, pauses,
resumes and stops work: trainings, checks, pushes and model downloads.

```sh
the dash                                # serves 127.0.0.1:7878 on the workspace's store, prints the address
the dash --no-control                   # read only: shows the command to copy instead of a button
the dash snapshot --run RUN_A RUN_B --out two-runs.html       # one offline file, no control
cargo run -p the-dash --example serve_synthetic -- --serve    # look around without a store of your own
```

| Page | Answers |
| --- | --- |
| Now | what is live, and what needs you (failed, stale, scratch, a nearly full disk) |
| Operate | start training (one fold, or a matrix over folds, seeds and arms), evaluation, checks and dataset builds; the jobs, their logs, Pause, Resume and Stop |
| Runs | every run, filtered and grouped; tick two to eight to compare |
| Run | one run, opened from a list (not in the rail): is it learning, is the score honest, curves, checkpoints, recipe, log |
| Matrix | a plan as folds by arms, with Verdict's own summary row; a cell opens its run, or Compare for several seeds |
| Compare | what differs between runs, scored under one gallery key |
| Models | the registry; download, verify, resolve a pin, prepare a dataset's text targets |
| Devices, Library, Store | the devices, the parts and plans, any artifact by key |
| Sync | push the store to the remote tier (a Google Drive folder, say) and read its status |

- A score is always a [score bar](glossary.md#score-bar) (`crates/the-dash/assets/parts/scorebar.js`): chance tick,
  floor band, interval and basis line. It refuses to draw a bare number.
- Held-out numbers appear once, stamped "held out, scored once", and never on a curve.
- Redone work is drawn as a faint ghost behind the curve that replaced it, not hidden.

### Running work from the page

![How the dashboard runs a job: ask, see the command, start, run](img/dashboard-jobs.svg)

Every button starts a [job](glossary.md#job): the `the` command its form shows, run by the server as a child. The
command shown comes from the server (`GET /api/ops/command`), so what you copy is what runs.

- Defaults fit this machine, with reasons. Several folds, seeds or arms make one `the train matrix`: a worker, and a
  training slot, per device. Models recommends the largest text encoder on a large GPU, else the smallest stored.
- A push goes to the configured tier, an empty folder, or one holding a push's `the-tier` file; never into `.git`
  or the workspace outside `res/`. Every job, a resume from a run's page too, ends when `the dash` stops.
