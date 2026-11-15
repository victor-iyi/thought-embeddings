# Views

A [view](../glossary.md#view) is something computed on top of [THE-IR](../ir/README.md). It answers a question a model
asks, such as "which samples belong to each fixation?" or "which sentences train and which test?".

Views live in the crate `the-view` (`crates/the-view`). They read only THE-IR. They never name a dataset or a
source format, so every view works on every dataset.

Every view is built today. Python mirrors the Rust API in
`thought_embeddings.view` ([Frames, fits and batches](frames.md#python)).

| View                                    | Answers                                                                | Page                           |
| --------------------------------------- | ---------------------------------------------------------------------- | ------------------------------ |
| [epochs](../glossary.md#epoch)          | which rows of a stream each event contributes                          | [Epochs](epochs.md)            |
| [NaN runs](../glossary.md#nan-runs)     | where a stream's samples are NaN                                       | [Masks](masks.md)              |
| [masks](../glossary.md#mask)            | which words or trials have data, and which samples of an epoch are NaN | [Masks](masks.md)              |
| [splits](../glossary.md#split)          | which units train, validate, test or calibrate in each fold            | [Splits](splits.md)            |
| [frames](../glossary.md#frame)          | the epochs read one way: channels, reference, rate, a fold             | [Frames](frames.md)            |
| [fits](../glossary.md#fitted-transform) | a z-score or an alignment learned in a frame, typed by what it saw     | [Frames](frames.md)            |
| [batches](../glossary.md#packed-batch)  | epochs packed for a model, unpadded, with what each one is             | [Frames](frames.md)            |
| [band power](../glossary.md#band-power) | each epoch's mean envelope per channel and frequency band              | [Frames](frames.md#band-power) |

On this page:

- [A view stores indexes, not samples](#a-view-stores-indexes-not-samples)
- [Opening a view](#opening-a-view)
- [How the views join](#how-the-views-join)
- [What is stored, and when it is a hit](#what-is-stored-and-when-it-is-a-hit)
- [The same on one thread as on many](#the-same-on-one-thread-as-on-many)
- [Synthetic datasets](#synthetic-datasets)
- [Examples to run](#examples-to-run)

## A view stores indexes, not samples

A view does not copy samples. It writes small tables of numbers that point into the recordings. The samples stay
where they are, memory-mapped in THE-IR.

For example, an epoch is a few rows that say "part 0, from row 1300, 40 rows". Reading the epoch gives a slice of
the mapped part file.

Each view is one small [artifact](../glossary.md#artifact) in the store. It is built once, on all cores, and then
found again on every later call.

## Opening a view

A `View` is one dataset in one store (`crates/the-view/src/view.rs`, `View`). Every view is made from it.

```rust,ignore
use the_ir::{EventKind, StreamKind};
use the_view::{Epoch, View};

// The dataset pinned as `zuco1` in this store, every recording selected.
let view = View::open(&store, "zuco1")?;

// Ask the dataset what it calls its neural stream. Do not write `eeg` in code that must fit any dataset.
let stream = view.stream(StreamKind::Neural)?;

let epochs = view.epochs(&Epoch::new(EventKind::Fixation, stream))?;
```

| Call                                           | What it does                                                                    |
| ---------------------------------------------- | ------------------------------------------------------------------------------- |
| `View::open(&store, id)`                       | opens the dataset the store pins as `dataset.<id>`                              |
| `View::new(&store, key, dataset)`              | the same, for a `Dataset` you already opened; `key` is its index artifact's key |
| `view.tasks(&["read"])`                        | the same view, narrowed to the recordings of some tasks                         |
| `view.stream(kind)`                            | the name of the one stream of that kind, such as `eeg`                          |
| `view.recordings()`                            | the selected recordings' index entries, in index order                          |
| `view.key()`, `view.dataset()`, `view.store()` | the index key, the opened dataset, the store                                    |
| `view.with_cancel(cancel)`, `view.cancel()`    | the same view whose builds stop when `cancel` fires; the token it carries       |

`View::open` returns `ViewError::NotBuilt` when no such dataset is pinned.

Four things to know about a `View`:

- **Narrowing builds nothing.** A view narrowed to a task reads the same artifacts as the whole dataset. It only
  selects rows of them. `tasks` returns an error for a task the dataset does not have.
- **`stream` refuses to guess.** It returns an error when the selected recordings have no stream of the kind, or
  have such streams under several names.
- **A build can be stopped.** A view carries a [`Cancel`](../glossary.md#cancel). When it fires, the build in
  progress returns `ViewError::Cancelled` and publishes nothing ([Stopping a build](cancel.md)).
- **A view is refused before any work.** If a dataset lacks a [capability](../ir/README.md#capabilities) the view needs,
  the call returns `ViewError::Unmet` and computes nothing. If some selected recordings lack the stream, it returns
  `ViewError::NoStream` and lists them (`crates/the-view/src/error.rs`, `ViewError`).

A `View` keeps what it opened. Each recording is opened once, on first use. The tables of the views asked for last
stay open too, up to 16 of each kind (`Opened::KEPT` in `crates/the-view/src/view.rs`). So asking the same `View`
for the same view again costs one store lookup. It does not walk the rows again.

## How the views join

The views fit together. A fold lists units. A unit lists its epochs. An epoch gives its samples.

```mermaid
flowchart LR
  split["Splits<br/>a fold's Members"] -->|"unit rows"| masks["Masks<br/>units and their epochs"]
  masks -->|"epoch rows"| epochs["Epochs<br/>segments"]
  epochs -->|"part, start, rows"| ir["THE-IR<br/>mapped samples"]
  nan["Nan<br/>runs per part"] -->|"NaN per epoch"| masks
```

This is the loop that fills a training batch (`crates/the-view/src/splits/members.rs`, `Members`):

```rust,ignore
let stream = view.stream(StreamKind::Neural)?;
let epochs = view.epochs(&Epoch::new(EventKind::Sentence, stream))?;
let masks = view.masks(&epochs, EventKind::Sentence)?;
let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

// Fold 0. A member is a row of the masks' units. The unit lists its epochs as rows of the epochs table.
let members = splits.members(0);

for &unit in members.role(Role::Train) {
  for &row in masks.epochs_of(unit as usize) {
    let (recording, epoch) = epochs.at_row(usize::try_from(row)?).ok_or("a selected recording")?;

    for segment in recording.segments_of(epoch) {
      let samples = recording.samples(segment)?;   // a slice of the mapped part: rows x channels
    }
  }
}
```

The join works because two tables list the same units in the same order: `Masks::units` and `Splits::unit_rows`,
for the same unit kind. A row in one is a row in the other.

The example `fold_to_samples` runs this loop and asserts every count.

## What is stored, and when it is a hit

Nine kinds of artifact are written. Each has a [key](../glossary.md#key) made from its
[spec](../glossary.md#spec) and its inputs. Asking for the same thing again is a [hit](../glossary.md#hit): the store
finds the artifact and nothing is computed.

| Kind                 | One artifact per             | The key is made from                                                       | Version constant        |
| -------------------- | ---------------------------- | -------------------------------------------------------------------------- | ----------------------- |
| `view.epochs`        | (spec, dataset)              | the `Epoch` spec and every recording's key                                 | `EPOCHS_VERSION`        |
| `view.nan_recording` | one large recording's stream | the content hashes of that stream's part files, in part order              | `NAN_RECORDING_VERSION` |
| `view.nan`           | (dataset, stream)            | the stream's name and every recording's part hashes                        | `NAN_VERSION`           |
| `view.masks`         | (epochs artifact, unit kind) | the epochs key, the NaN runs key, the unit kind                            | `MASKS_VERSION`         |
| `view.split_units`   | (dataset, unit kind)         | the unit kind and what it reads of each recording                          | `SPLIT_UNITS_VERSION`   |
| `view.splits`        | (spec, units)                | the `Split` spec and the content hash of the units artifact                | `SPLITS_VERSION`        |
| `view.resampled`     | (recording, stream, ratio)   | the recording's key, the stream's name and the ratio                       | `RESAMPLED_VERSION`     |
| `view.fit`           | (frame, fit spec, groups)    | the frame's id without its fold, the `Fit`, its basis, each group's epochs | `FIT_VERSION`           |
| `view.band_power`    | (frame, bands)               | the frame's id without its fold, the `Bands`                               | `BAND_POWER_VERSION`    |

The recipes are in `crates/the-view/src/epochs/open.rs` (`View::epochs`), `crates/the-view/src/nan_runs/build.rs`
(`recording_runs`), `crates/the-view/src/nan_runs/read.rs` (`open_nan`), `crates/the-view/src/masks/read.rs`
(`View::masks`), `crates/the-view/src/splits/units.rs` (`split_units`), `crates/the-view/src/splits/members.rs`
(`View::splits`), `crates/the-view/src/resample/mod.rs` (`View::resampled`) and
`crates/the-view/src/transform/build.rs` (`Frame::fit`) and `crates/the-view/src/band/build.rs` (`Frame::band_power`). A frame and a batch are not stored: a frame's id keys its
fits (`FRAME_VERSION`). A version constant is part of its artifact's key. Raising it builds that view again.

What `view.split_units` reads of each recording is listed in [Splits](splits.md#the-artifacts).

The keys are chosen so that a change rebuilds only what it must:

| You change                                      | What is still a hit                                         |
| ----------------------------------------------- | ----------------------------------------------------------- |
| nothing: you ask again                          | everything                                                  |
| the tasks a view is narrowed to                 | everything: narrowing selects rows                          |
| the dataset's card                              | the epochs: their key names the recordings, not the index   |
| a recording's events, with the same samples     | that recording's NaN runs: they are keyed on the part files |
| one recording of a dataset                      | the NaN runs of every other recording                       |
| the dataset, lowered again with no unit changed | the split: it is keyed on the units' content                |
| a split's protocol, seed or share               | the split units: every split of a unit kind shares them     |
| the epochs spec or the unit kind of the masks   | the NaN runs: new masks read no sample                      |

Every call says what happened. `Epochs::outcome`, `Nan::outcome`, `Masks::outcome` and `Splits::outcome` return the
store's [outcome](../glossary.md#outcome): `Created` when this call built the artifact, `Hit` when it was found.

A build holds a bounded amount in memory. Epochs and masks are built a batch of recordings at a time. A batch is
closed once it holds 2^18 rows (`BATCH_ROWS` in `crates/the-view/src/batch.rs`). Each batch is built on all cores
and appended in index order.

## The same on one thread as on many

Every view is built on all cores. The bytes it writes do not depend on how many cores there are. One thread and
sixteen threads give the same files, and so the same keys and the same hits.

A test checks this for each view. Each builds the view in a fresh store on a pool of one thread, builds it again on
a larger pool, and compares the content hash of every `view.*` artifact:

| View       | Test                                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------------ |
| epochs     | `crates/the-view/tests/epochs.rs`, `epochs_are_the_same_bytes_on_one_thread_as_on_every_core`                      |
| NaN runs   | `crates/the-view/tests/nan.rs`, `the_runs_are_the_same_bytes_on_one_thread_as_on_every_core`                       |
| masks      | `crates/the-view/tests/masks.rs`, `masks_are_the_same_bytes_on_one_thread_as_on_every_core`                        |
| splits     | `crates/the-view/tests/splits.rs`, `a_split_is_the_same_on_one_thread_as_on_every_core`                            |
| frames     | `crates/the-view/tests/frames.rs`, `fits_resampling_and_batches_are_the_same_bytes_on_one_thread_as_on_every_core` |
| band power | `crates/the-view/tests/band.rs`, `band_power_is_the_same_bytes_on_one_thread_as_on_every_core`                     |

Seeded choices do not depend on the machine either. A split draws its validators and its stimuli from a small
seeded generator that gives the same numbers on every platform (`crates/the-view/src/splits/seeded.rs`, `Seeded`).

## Synthetic datasets

The module `the_view::testing` builds small made-up datasets straight into a store
(`crates/the-view/src/testing/mod.rs`). They name no real dataset. Tests, doctests and examples run on them, so
none of those need any data. The module is compiled only with the crate's `testing` feature.

| Builder                                                               | What it makes                                                                                 |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `trials`                                                              | cued trials with class labels, continuous 64-channel EEG at 1 kHz, no gaze, three subjects    |
| `trial_cohort`                                                        | `trials` with five subjects: enough for a split                                               |
| `reading`                                                             | two subjects reading three sentences; EEG and gaze at 500 Hz; words fixated 0 to 3 times      |
| `readers`                                                             | six subjects in two tasks, with shared and near-duplicate stimuli: what splits are tested on  |
| `partial_readers`, `shifted_readers`, `odd_readers`, `sparse_readers` | `readers` with one thing changed each                                                         |
| `blocks`                                                              | trials nested in block trials, with NaN samples and one trial with two extents                |
| `dropouts`                                                            | three subjects in two tasks, with NaN in the second and third recordings                      |
| `cohort`                                                              | a reading dataset of any size (`CohortSize`): you choose subjects, sentences, words, channels |

Each builder takes a store and an id, builds the recordings and the index, pins the dataset as that id, and returns
the index key:

```rust,ignore
let root = the_view::testing::tempdir()?;                // a scratch folder under the workspace's res/tmp
let store = the_store::Store::open(root.path())?;
the_view::testing::reading(&store, "reading")?;

let view = the_view::View::open(&store, "reading")?;
```

Two details make the fixtures good test data:

- `tempdir` makes its folder under the workspace's `res/tmp` and removes it when dropped. Nothing is written
  outside `res/`.
- Every sample is a different number for every (recording, row, channel) (`sample` in the same file). So a view
  that reads the wrong row or the wrong channel is caught.

`trials` is shaped unlike a reading dataset: trials, class labels, no gaze, 1 kHz. The epochs, masks and splits tests
run on it, or on `trial_cohort`, as well as on the reading datasets.

## Examples to run

Every example below runs with no arguments on a synthetic dataset and needs no data. It builds the dataset into a
scratch store under `res/tmp` and removes it on exit.

| Command                                           | Shows                                                                |
| ------------------------------------------------- | -------------------------------------------------------------------- |
| `cargo run -p the-view --example fold_to_samples` | the whole join: epochs, masks, a split, and a fold's samples         |
| `cargo run -p the-view --example train_batches`   | a frame in one fold, a z-score and an alignment, packed batches      |
| `cargo run -p the --example epochs`               | every epochs view a dataset allows, timed and checked against THE-IR |
| `cargo run -p the --example masks`                | per recording: units fixated, units with samples, NaN counts         |
| `cargo run -p the --example splits`               | every protocol's split, with its folds, exclusions and skipped folds |
| `cargo run -p the --example sentence_eeg`         | one sentence: its text, its samples, each word's fixations           |
| `cargo run -p the --example pipeline`             | a made-up dataset from source files to epochs, masks and splits      |

The four examples `epochs`, `masks`, `splits` and `sentence_eeg` also run on a real dataset. Build it first, then
name it:

```sh
cargo run -p the-cli -- ingest build --dataset zuco1
cargo run --release -p the --example epochs -- --dataset zuco1
```

With `--dataset` they open the workspace's own store, as the `the` binary does
(`crates/the/examples/common/mod.rs`, `Common`).

| Example        | Its own flags                                                                |
| -------------- | ---------------------------------------------------------------------------- |
| `epochs`       | `--stream NAME`, `--no-check`                                                |
| `masks`        | `--stream NAME`, `--task NAME` (repeatable), `--feature NAME`, `--keep`      |
| `splits`       | `--seed N`                                                                   |
| `sentence_eeg` | `--recording N`, `--sentence N`, `--stream NAME`, `--channels N`, `--rows N` |

All four also take `-v`, `-q` and `--help`. `--stream` defaults to the dataset's one neural stream.

The `pipeline` example takes no arguments. Its stages 9 to 11 are the views: one epoch per sentence, the masks over
them, and leave-one-subject-out folds (`crates/the/examples/pipeline/main.rs`, `views`).

Run an example twice against a real dataset to see the hits. The first run builds each view. The second run finds
it: the outcome it logs changes from created to hit.
