<!-- markdownlint-disable no-inline-html first-line-h1 table-column-style no-emphasis-as-heading -->
<div align="center">

<img src="docs/img/hero.svg" width="100%" alt="An animated loop: a brain's neural signal is cut into one window per event, a trained encoder turns it into a vector, and the vector is pulled towards the text the event carried">

# thought-embeddings

<h3><i>Thought Embeddings: a universal neural codec</i></h3>

**Any neural signal in. One shared space out. Words back.**<br>
Vectors that do not care whose brain, which sensor or which lab they came from.

[![Rust 2024](https://img.shields.io/badge/Rust-2024_edition-b7410e?logo=rust&logoColor=white)](rust-toolchain.toml)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776ab?logo=python&logoColor=white)](bindings/python/README.md)
[![Burn](https://img.shields.io/badge/models_on-Burn-ff6f00)](crates/the-nn)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-2ea44f)](LICENSE)

[What it is](#what-is-a-thought-embedding) ·
[Any signal](#one-codec-any-neural-signal) ·
[Quick start](#quick-start) ·
[Python](#the-python-api) ·
[How it works](#how-it-works) ·
[Docs](docs/README.md) ·
[Glossary](docs/glossary.md)

</div>

---

## What is a thought embedding?

> **Think of it like a codec.** An audio codec takes sound from any microphone and turns it into one format every
> player understands. A thought-embedding codec takes neural signal from any head, any cap and any scanner, and turns
> it into one vector that means what the person was taking in or thinking: a sentence read, a story heard, a word
> imagined. A decoder then turns that vector back into words.
>
> Twelve people read *"rain fell all night"* in an EEG cap. Their recordings look nothing alike: different heads,
> different caps, different noise, different speeds. Yet they all took in the same thing. The thought embedding is the
> one point they should all land on, with the person taken out.

The codec has two halves. A trained encoder $`f_\theta`$ turns the neural signal $X$ into a thought embedding $z$; a
decoder $D$ (a frozen language model, steered by a small trained bridge) turns $z$ back into open-vocabulary text:

```math
\underbrace{X_{s,u}}_{\text{neural signal}}
\;\xrightarrow{\ \ \text{encode}\ f_\theta\ \ }\;
\underbrace{z_{s,u} \in \mathbb{R}^{d}}_{\text{thought embedding}}
\;\xrightarrow{\ \ \text{decode}\ D\ \ }\;
\underbrace{\hat{y}}_{\text{text}}
```

Here $`X_{s,u}`$ is what subject $s$'s sensors recorded during the event $u$: a sentence read, a word heard, a word
imagined, an image seen. A frozen text model $g$ places the text of that event (what was read or heard, or a cued
trial's label) in the same space, and the encoder is trained so that

```math
t_u = g\left(\mathrm{text}(u)\right),\ \lVert t_u \rVert = 1,
\qquad
\frac{z_{s,u}}{\lVert z_{s,u} \rVert} \approx t_u \quad \text{for every subject } s
```

*for every* $s$ includes a subject the encoder never saw. That single requirement is what makes this hard, and what
every part of this repository is built to test honestly.

### The five properties

A vector only earns the name if it meets all five. Each one comes with the experiment that would expose it.

|   #   | Property                           | In plain words                                   | Tested by                                                                                        |
| :---: | ---------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
|   1   | **Subject invariance**             | a new person lands in the same place             | leave one subject out ([LOSO](docs/glossary.md#loso)): train on all but one, score only that one |
|   2   | **Compositionality**               | words build sentences inside the space too       | word -> sentence structure in the embedding                                                      |
|   3   | **Device and montage agnosticism** | a different cap, or a different lab, still works | train on one cap or dataset, score on another                                                    |
|   4   | **Decodability**                   | the vector can be turned back into words         | text generated from the embedding by a frozen language model                                     |
|   5   | **Falsifiability**                 | it beats every trick that uses no brain at all   | must clear brain-free [floors](docs/glossary.md#floor): length, word pieces, gaze                |

## One codec, any neural signal

`the` is not built for one dataset, one sensor or one task. Every dataset enters through an
[adapter](docs/glossary.md#adapter) that lowers it once into **THE-IR**, one layout for any neural recording. After
that, the views, the encoder, the loss and Verdict never ask where the data came from: they ask only for the
[capabilities](docs/glossary.md#capability) they need.

```mermaid
flowchart LR
  subgraph any["any neural signal"]
    direction TB
    read["EEG + gaze<br/>reading"]
    listen["MEG<br/>listening"]
    speech["iEEG<br/>imagined and inner speech"]
    image["fNIRS · fMRI<br/>images and concepts"]
    free["free thought<br/>open vocabulary"]
  end
  read --> adapter["adapter<br/>one per dataset"]
  listen -.-> adapter
  speech -.-> adapter
  image -.-> adapter
  free -.-> adapter
  adapter --> ir[("THE-IR")]
  ir --> encode["encode<br/>thought encoder"]
  encode --> z(["thought embedding z"])
  z --> verdict["Verdict<br/>against brain-free floors"]
  z -.-> decode["decode<br/>frozen LM + bridge"]
  decode -.-> text["text"]
  classDef planned stroke-dasharray: 5 5
  class listen,speech,image,free,decode,text planned
```

Solid: running today. Dashed: modelled, or planned, with no adapter or phase finished yet.

| THE-IR already holds | Values                                                                                                  | In code                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| **Modalities**       | EEG, MEG, EEG + MEG, iEEG and ECoG, fNIRS, fMRI                                                         | `Modality` in `crates/the-ir/src/card.rs`                   |
| **Paradigms**        | natural reading, RSVP reading, listening, imagined speech, inner speech, overt speech, image viewing    | `Paradigm`, same file                                       |
| **Events**           | a sentence, a word, an eye fixation, a word onset, a cued trial (an imagined word, an image, a concept) | `EventKind` in `crates/the-ir/src/layout/codes.rs`          |
| **Streams**          | neural, gaze, audio, auxiliary                                                                          | `StreamKind`, same file                                     |
| **Sensors**          | any montage: the encoder reads where each sensor sits, never a channel index                            | [montage agnosticism](docs/glossary.md#montage-agnosticism) |

A cued trial carries its label as its text, so an imagined word is scored with the same loss and the same Verdict as
a sentence read. The demo workspace has a dataset of that shape beside the reading one: `demo-trials`, synthetic
imagined-speech EEG of five subjects.

> [!NOTE]
> **Where it starts, and where it is heading.** Reading comes first because it gives exact word timing and lets many
> people take in the very same sentence. The adapters written so far are ZuCo 1.0 and 2.0: EEG with eye tracking,
> during natural reading. The aim is the whole range: listening, imagined and inner speech, other sensors, and in the
> end free thought, decoded in open vocabulary. A new kind of data needs an adapter, and nothing downstream changes.

<!-- markdownlint-disable-next no-blanks-blockquote -->
> [!IMPORTANT]
> **No result is claimed here yet.** The data, evaluation and training crates are implemented and tested, and what
> has run end to end is a synthetic [demo workspace](docs/glossary.md#demo-workspace). Every number this page prints
> comes from that demo, says so, and is not evidence about brains. Decoding to text is a later phase: `the decode`
> exits with status 2 today.

## Quick start

You need [rustup](https://rustup.rs); the pinned toolchain installs itself. No data and no download: the demo
workspace holds six synthetic readers and a tiny text encoder.

```sh
cargo build --release -p the-cli                                  # the `the` binary, once
cargo run --release -p the --example demo_workspace -- res/demo  # synthetic data, made locally
cd res/demo && alias the=../../target/release/the                # commands find the catalogue from here
unset THE_STORE                                                   # so they use this workspace's store
```

Plan an experiment, train one fold, and look at it:

```sh
the train plan demo --dataset demo --arms base --seeds 1    # one pending run per held-out subject, with its key
the train run  demo --dataset demo --held-out S1 --seed 1   # trains, then prints the held-out scorecard
the runs ls                                                 # state, progress and id of every run
the dash                                                    # the live dashboard: open the address it prints
```

> [!TIP]
> Run the same `the train run` again: the run is found in the [store](docs/glossary.md#store) and nothing trains.
> Press Ctrl-C during a run and it stops at its next safe point with its state saved; the same command continues it.

The same commands train on a dataset that is not reading at all: synthetic imagined-speech EEG, one cued word per
trial, the word as its text.

```sh
the train run demo-trials --dataset demo-trials --held-out P01 --seed 1
```

<details>
<summary><b>What the scorecard looks like</b> (demo output, synthetic data)</summary>

A score never travels alone. This is the first metric of the demo run above, as Verdict prints it:

```text
top-1 0.1250 [0.0000, 0.3750] (95% CI), chance 0.1667, binomial p 7.674e-1
  basis: demo on a text gallery (key d3d96ee2e1e2), positives: the one text read; 8 of 8 queries scored
         (0 excluded for no positive, 1 unlabelled), denominator 8; candidates per query: mean 6.0, median 6,
         range 6 to 6; fitted on a train split of 24 readings; model fit: trained on 5 subjects
         (S2, S3, S4, S5, S6), none scored
  floors: 0 of 6 cleared
    length +-0: 0.1667, score minus floor [-0.1667, 0.2083] (95% CI), not cleared
    ...
```

A model trained for seconds on six made-up readers clears no floor, and the card says so in its own words.

</details>

### With real data

ZuCo 1.0 and 2.0 are implemented: EEG with eye tracking, recorded during natural reading.

```sh
the datasets                                 # every dataset known, and which are built here
the ingest build --dataset zuco1 --fetch     # download, parse once, lower to THE-IR, index, pin
the ingest verify --dataset zuco1            # check our parse against an independent reader's digests
the verdict floors --dataset zuco1 --loso    # how far each brain-free floor gets, per held-out subject
```

> [!NOTE]
> Source files go to `res/data/<id>` and every result to `res/store`, both inside the workspace and both ignored by
> git. Set `THE_DATA` or `THE_STORE` to put them elsewhere. [Where things live](docs/guide.md#where-things-live) has
> the whole list.

## The Python API

The Python package is the same Rust core, so Python and the command line never give different answers. Arrays come
back as read-only NumPy views of the stored files, with no copy.

```sh
cd bindings/python && uv sync      # builds the Rust extension (Python 3.14)
```

```python
import contextlib
import tempfile

import the  # the package `thought_embeddings`, under a short name

demo = the.demo_workspace(tempfile.mkdtemp())  # synthetic readers and a tiny text model: no download
store = the.Store(demo.store)

# Read a dataset in THE-IR: the same calls work on zuco1, zuco2 or any dataset an adapter lowers.
data = the.ir.dataset(store, 'demo')
texts, recording = data.texts(), data.recording(0)
for event, eeg in recording.epochs('sentence', 'eeg'):  # (samples, channels) float32
    print(texts[recording.text(event)], eeg.shape)      # ('sentence', 'rain fell all night') (100, 4)
    break

# Plan and train: one run per held-out subject.
with contextlib.chdir(demo.root):  # the catalogue is found from the working directory
    plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])
    run = the.train.run(store, plan[0], device='flex')  # Ctrl-C stops it, state kept

print(run.report()['text'])  # Verdict's scorecard: every metric with its basis, chance level and floors
```

<details>
<summary><b>More from Python</b>: async, scoring your own embeddings, views</summary>

Every long call has an awaitable twin in `the.aio`, with the same arguments and the same result:

```python
import asyncio

demo = asyncio.run(the.aio.demo_workspace(tempfile.mkdtemp()))
```

Score embeddings that came from anywhere, on an honest basis:

```python
embeddings = the.verdict.Embeddings.load('run.npz')
card = the.verdict.score(embeddings, trained_on='all-but-holdout', gallery='cross-reader-band', tol=1, holdout='S0')
print(card.top1)  # value, interval, chance, p, basis and every floor
```

Cut a dataset into epochs, folds and batches for a model of your own:

```python
view = the.view.View(store, 'demo')
epochs = view.epochs('sentence', view.stream('neural'))
masks, splits = view.masks(epochs, 'sentence'), view.splits('loso', 'sentence')
frame = view.frame(epochs, reference='average').fold(masks, splits, 0)
batch = frame.pack(frame.role('train')[:8], frame.fit('zscore'))  # fitted on the training role only
```

</details>

<details>
<summary><b>Every module</b></summary>

| Import        | Holds                                                            |
| ------------- | ---------------------------------------------------------------- |
| `the`         | `Store`, `demo_workspace`, `init_logging`, `__version__`         |
| `the.store`   | the content-addressed store: artifacts, pins, verification       |
| `the.ingest`  | `fetch`, `build`, `verify`, `probe`: a dataset into the store    |
| `the.ir`      | `dataset`, `Dataset`, `Recording`, `Stream`: THE-IR, read back   |
| `the.data`    | the native artifacts of ZuCo 1.0 and 2.0                         |
| `the.view`    | epochs, masks, splits, frames, fitted transforms, packed batches |
| `the.verdict` | `score`, `loso`, `floors`, `Scorecard`, `Metric`                 |
| `the.compute` | devices and backends                                             |
| `the.models`  | the text-model registry, pinned Hub files                        |
| `the.text`    | text targets, tokenisers                                         |
| `the.nn`      | the models, their cost, embeddings                               |
| `the.weights` | safetensors, PyTorch, ONNX and Burn weights                      |
| `the.train`   | recipes, plans, runs, the run matrix                             |
| `the.runs`    | list, read and verify runs                                       |
| `the.dash`    | the dashboard and its snapshots                                  |
| `the.aio`     | the awaitable twin of every long call                            |

The full reference, with logging, devices and the examples, is
[`bindings/python/README.md`](bindings/python/README.md).

</details>

## How it works

![The system on one page: source files, ingest, THE-IR, views, training and Verdict over the store, coloured by the
docs page that explains each](docs/img/system-map.svg)

Each dataset has its own file format. An [adapter](docs/glossary.md#adapter) reads that format **once** and writes the
data in one common form, **THE-IR**. Everything after the adapter reads only THE-IR, so an experiment written once runs
on any dataset that has what it needs. Three ideas hold it together.

<table>
<tr>
<td width="33%" valign="top">

**1. A dataset says what it can give**

Its [capabilities](docs/glossary.md#capability). An experiment says what it needs. The two are compared before
anything runs, and a mismatch is refused with the name of what is missing.

</td>
<td width="33%" valign="top">

**2. A text is named by its content**

A sentence's id is a hash of its level and its normalised text. The same sentence read by 12 subjects, or found in two
datasets, has one id: pairing readers is a join, not a guess.

</td>
<td width="33%" valign="top">

**3. Every costly result is stored once**

A result is an [artifact](docs/glossary.md#artifact) named by a hash of what made it. Ask again and the store hands it
back. Stop halfway, and a rerun does only the rest.

</td>
</tr>
</table>

| An experiment needs                  | ZuCo 1.0 and 2.0       | Result                            |
| ------------------------------------ | ---------------------- | --------------------------------- |
| `subjects.multi`                     | have it                | ✅ runs                            |
| `neural.word_onset\|neural.fixation` | have `neural.fixation` | ✅ runs: either one is enough      |
| `neural.trial`                       | do not have it         | ⛔ refused, naming what is missing |

### What training optimises

![Three readings pass through the trained encoder and three texts through a frozen text model: each reading is pulled
to the text that was read, pushed from another text of about the same length, and never compared with a text outside
the length band](docs/img/training-objective.svg)

The [thought encoder](docs/glossary.md#thought-encoder) reads one window of EEG per fixated word, from wherever the
electrodes sit, so one set of weights runs on any montage. It is trained with a symmetric, multi-positive InfoNCE
loss (`crates/the-train/src/objective/mod.rs`, `Objective`). For each reading $i$ in a batch, with unit vectors
$`\hat z_i`$ and text targets $`t_j`$:

```math
\mathcal{L}_{e \to t} = -\frac{1}{|V|} \sum_{i \in V} \log
  \frac{\sum_{j \in P(i)} \exp\left(s\, \hat z_i \cdot t_j\right)}
       {\sum_{k \in K(i)} \exp\left(s\, \hat z_i \cdot t_k\right)}
\qquad
\mathcal{L} = \tfrac{1}{2}\left(\mathcal{L}_{e \to t} + \mathcal{L}_{t \to e}\right)
  + \lambda_v \mathcal{L}_{\mathrm{var}} + \lambda_c \mathcal{L}_{\mathrm{cov}}
```

| Symbol                                                     | Meaning                                                                                   |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| $V$                                                        | the real readings of the step                                                             |
| $P(i)$                                                     | the positives: the text reading $i$ was of                                                |
| $K(i)$                                                     | the candidates: texts within `loss.band` words of its length and, by default, in its task |
| $s$                                                        | a learned logit scale, $`\min(e^{\theta}, s_{\max})`$                                     |
| $`\mathcal{L}_{\mathrm{var}}, \mathcal{L}_{\mathrm{cov}}`$ | variance and covariance terms that keep the space from collapsing                         |

> [!WARNING]
> **Why the length band matters.** Without it a model can score by telling long sentences from short ones, and a
> reading's length is in the recording itself: one window per fixated word. Only texts of about the same length
> compete, so length alone cannot win.

### How it is scored

![One query and its gallery of other readers' readings within one word of its length; the model's score and a length
floor rank the same positives, and the floor is cleared only when the paired interval of their per-query difference
lies above 0](docs/img/verdict-basis.svg)

**Verdict** (`crates/the-verdict`) ranks, for each query, the candidates of its [gallery](docs/glossary.md#gallery).
A number never leaves it without its [basis](docs/glossary.md#basis): the gallery, the positives, the denominator, the
fit and the [chance level](docs/glossary.md#chance-level). For top-1 on a full gallery $`G_q`$ with positives $`P_q`$:

```math
\text{chance}_q = \frac{|P_q|}{|G_q|}
\qquad
\mathrm{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\mathrm{rank}_q}
\qquad
\text{floor cleared} \iff \mathrm{CI}_{95\%}\left(\tfrac{1}{|Q|} \sum_{q \in Q} \left(\text{score}_q - \text{floor}_q\right)\right) > 0
```

A [floor](docs/glossary.md#floor) is a score made with no brain in it (word count, sub-word pieces, gaze), ranked on
the very same queries, candidates and positives. The interval is a paired bootstrap, so the score and the floor are
redrawn together. Ties get their expected rank, and a query with no positive among its candidates is left out and
counted, never scored as zero.

> [!CAUTION]
> Model selection never sees the held-out subject. The training code cannot even ask for one of its rows: the
> sampler, the feed, the fit and the selection take a `TrainFrame`, which cannot yield one
> (`crates/the-train/src/guard/mod.rs`).

## Datasets

The first two adapters, both EEG with eye tracking during reading:

| id      | Status        | Device                             | Paradigm                      | Subjects | Source                             |
| ------- | ------------- | ---------------------------------- | ----------------------------- | :------: | ---------------------------------- |
| `zuco1` | ✅ implemented | 128-channel EGI HydroCel + EyeLink | natural reading (SR, NR, TSR) |    12    | [OSF q3zws](https://osf.io/q3zws/) |
| `zuco2` | ✅ implemented | same rig and lab as ZuCo 1.0       | natural reading (NR, TSR)     |    18    | [OSF 2urht](https://osf.io/2urht/) |

[`datasets/registry.toml`](datasets/registry.toml) is where every dataset is recorded, with the evidence its fields
were checked against: implemented ones, and the planned and candidate ones as they are researched. Bringing in any
other neural recording (another sensor, another paradigm, another lab) is an adapter and nothing else:
[Adding a dataset](docs/data.md#adding-a-dataset) walks through it, and [`datasets/README.md`](datasets/README.md)
explains the registry.

## Where it stands

| Phase | What                                            | State                                         |
| :---: | ----------------------------------------------- | --------------------------------------------- |
|   0   | the content-addressed store                     | ✅ built                                       |
|   1   | THE-IR and the ingest engine; ZuCo 1.0 and 2.0  | ✅ implemented                                 |
|   2   | views and Verdict                               | ✅ implemented                                 |
|   3   | models on Burn, compute, weights, the model hub | ✅ implemented, gate not yet passed            |
|   4   | training, runs and the dashboard                | ✅ implemented, gate not yet passed            |
|   5   | transfer across tasks and datasets              | ⏳ planned: `the transfer` exits with status 2 |
|   6   | Telepath, the decoder                           | ⏳ planned: `the decode` exits with status 2   |
|   7   | Lens: saliency, attention, latency              | ⏳ planned: `the lens` exits with status 2     |
|   8   | a TPU engine                                    | 💤 deferred                                    |

Only the experiments in [`experiments/catalog.toml`](experiments/catalog.toml) are run; it holds recipes that name no
dataset, the way each is scored, and the datasets it runs on.

<details>
<summary><b>The <code>the</code> binary</b>: every command</summary>

```sh
the datasets [--tier N] [--all]
the obtain --dataset ID --model NAME
the ingest probe FILE | fetch | build [--fetch] | status | verify
the store status | ls | verify [KEY] [--force] | pin NAME KEY | unpin NAME | pins | gc [--apply] | push
the bench [--suite NAME] [--quick] [--no-save] [FILTER ...]
the verdict score --embeddings FILE.npz | floors --dataset ID
the train plan | run | matrix | worker | resume
the runs ls | show | events | diff | summary | verify | pause | resume | stop | seal | export | pin | unpin | rm | prune
the dash [--bind ADDR] [--port P] [--no-control] | snapshot (--run RUN... | --plan PLAN) --out FILE
the devices | models | parts | embed | weights
```

- `the COMMAND --help` lists every flag, and `--json` makes any command print JSON.
- `KEY` may be the first 4 or more characters of a key.
- `--store DIR` and `--remote DIR` choose the store and its remote tier.
- `transfer`, `decode` and `lens` name later phases and exit with status 2.

</details>

<details>
<summary><b>The crates</b></summary>

The system is written once, in Rust, and reached three ways:

| You want to     | Rust (`the` crate)            | Python (`import the`)              | Command line                       |
| --------------- | ----------------------------- | ---------------------------------- | ---------------------------------- |
| build a dataset | `the::ingest::build`          | `the.ingest.build(store, 'zuco1')` | `the ingest build --dataset zuco1` |
| read it back    | `the::ingest::pinned_dataset` | `the.ir.dataset(store, 'zuco1')`   | `the ingest status`                |
| list the pins   | `the::store::Store::pins`     | `store.pins()`                     | `the store pins`                   |
| pack a batch    | `the::view::Frame::pack`      | `frame.pack(rows, fit)`            | none: a model asks for it          |

| Crate          | What it holds                                                                                                 |
| -------------- | ------------------------------------------------------------------------------------------------------------- |
| `the-store`    | Content-addressed artifacts, verified reads, tiers, pins, GC, NPY columns, per-crate closures                 |
| `the-macros`   | The derives the store re-exports: `Closed` (a closed set of names) and `Id` (a typed identifier)              |
| `the-io`       | The one async runtime, for sockets and timers                                                                 |
| `the-ir`       | Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities             |
| `the-adapter`  | The adapter contract (Adapter, Native, Parity, Source) and shared format readers (MAT v5, MAT v7.3)           |
| `the-ingest`   | Dataset-agnostic engine: fetch (resumable, checksummed), single-read parse, lower, index, parity              |
| `the-data`     | Dataset adapters, one submodule per dataset (ZuCo 1.0, ZuCo 2.0), and the dataset registry                    |
| `the-view`     | Views over THE-IR for any dataset: epochs, segment policies, masks, splits, fitted transforms, packed batches |
| `the-verdict`  | Evaluation: metrics that carry their basis, brain-free floors and statistics                                  |
| `the-compute`  | Devices, backend settings, precision, counters and measurement: the one place that names a Burn backend       |
| `the-kernels`  | Custom CubeCL kernels, written only where a profile shows stock operations dominate                           |
| `the-formats`  | Weight containers without a tensor library: safetensors, PyTorch state dicts, ONNX, burnpack headers, digests |
| `the-hub`      | The model registry, pinned Hub files as store artifacts, and the licence of each model                        |
| `the-nn`       | Model definitions on Burn: the thought encoder, Qwen2.5 and Telepath's bridge                                 |
| `the-text`     | Text targets: native BERT-family and static encoders, tokenisers and the text artifacts a run reads           |
| `the-runs`     | Runs on disk: events, journal, segments, control, listing, retention, upload, claims and plans                |
| `the-train`    | Training: the stratified sampler, runs keyed by recipe and the fold x seed x arm matrix                       |
| `the-dash`     | The live dashboard: an HTTP server, its API, stream and control, embedded assets and device readings          |
| `the-telepath` | Telepath, the decoder: frozen Qwen2.5 steered by a trained bridge, gated by eight controls                    |
| `the-lens`     | Lens: saliency, attention and latency read-outs for one reading                                               |

Five more workspace members are not library crates: `the` (the Rust facade), `the-cli` (the binary), `the-bench` (the
benchmarks), `the-py` (the Python package, in `bindings/python`) and `the-testguard` (the test runner, in
`tools/testguard`).

</details>

## Documentation

New here? [docs/](docs/README.md) is seven short pages built around figures, and the [glossary](docs/glossary.md)
explains every special word.

| Page                                            | Read it to                                                                              |
| ----------------------------------------------- | --------------------------------------------------------------------------------------- |
| 🚀 [Guide](docs/guide.md)                        | run it: a first run with no data, the commands, where files go, Python, examples, tests |
| 🧠 [Getting a dataset in](docs/data.md)          | see how any dataset becomes THE-IR, and add one                                         |
| ⚖️ [Views and Verdict](docs/evaluation.md)       | cut a dataset into epochs, folds and batches, and score honestly                        |
| 🏋️ [Models, training and runs](docs/training.md) | follow a recipe from a model to a run on disk and the dashboard                         |
| 🧩 [How it fits together](docs/architecture.md)  | understand the store, keys and threads                                                  |
| 📓 [Notebooks](docs/notebooks.md)                | open, write and read the Jupyter notebooks, locally or on Colab                         |
| 📖 [Glossary](docs/glossary.md)                  | look up a word                                                                          |

## Development

```sh
scripts/check.sh                # everything CI runs: fmt, clippy, tests, docs, the Python package
scripts/check.sh --rust-only    # or --rust-lint, --rust-test, --python-only, --docs-only
```

[Tests and CI](docs/guide.md#tests-and-ci) has the details, including the test budgets.

## Licence

[MIT](LICENSE).
