# Views: masks and the NaN scan

A [mask](../glossary.md#mask) says what data is there. Which words have samples? Which were looked at? Which samples
of an epoch are NaN?

This page covers two views of `the-view`: the NaN runs of a stream, and the masks over an epochs view. Start with
[Views](README.md) for what a view is, and [Epochs](epochs.md) for epochs.

- [Three masks, kept apart](#three-masks-kept-apart)
- [Units](#units)
- [The NaN scan](#the-nan-scan)
- [NaN per epoch](#nan-per-epoch)
- [From a unit to its epochs, and back](#from-a-unit-to-its-epochs-and-back)
- [The artifacts](#the-artifacts)
- [The reports](#the-reports)

## Three masks, kept apart

The view keeps three masks. It never merges them. A consumer combines them as it needs
(`crates/the-view/src/masks/mod.rs`, the module docs).

| Mask           | Says                                                | Asked of |
| -------------- | --------------------------------------------------- | -------- |
| fixated        | the unit has at least one fixation event beneath it | a unit   |
| has samples    | the unit has at least one epoch in this epochs view | a unit   |
| NaN per sample | which elements of the epoch are NaN                 | an epoch |

They are different facts. Here are three words of recording 0 of the synthetic `reading` dataset, under fixation
epochs of the `eeg` stream with the default spec:

| Word    | Fixated | Has samples | Why                                                                          |
| ------- | ------- | ----------- | ---------------------------------------------------------------------------- |
| "the"   | no      | no          | the reader never looked at it                                                |
| "cat"   | yes     | yes         | one fixation, with EEG                                                       |
| "birds" | yes     | no          | its one fixation's EEG lies in another sentence's samples, so it is excluded |

Over the whole recording that is 10 words, 7 fixated and 6 with samples. The dataset is described in
`crates/the-view/src/testing/fixtures/reading.rs` (`reading`), and the three counts are asserted by the example on
`View::masks` in `crates/the-view/src/masks/read.rs`.

With `Containment::Keep` in the epochs spec, "birds" has samples too, and its segments are flagged
([Epochs](epochs.md#containment)).

**The fixated mask can be absent.** It exists only when the dataset has fixation events. A dataset without eye
tracking has no fixated mask. It is absent, not "all false". `Masks::has_fixated` says which.

## Units

A [unit](../glossary.md#unit-mask) is an event of the kind you ask about: a word, a trial, a sentence. The masks list
every event of that kind in every recording, whether or not it has an epoch.

```rust,ignore
use the_ir::EventKind;
use the_view::{Epoch, unit};

let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
let masks = view.masks(&epochs, EventKind::Word)?;

for row in masks.units() {
  let fixated = row[unit::FIXATIONS] > 0;      // -1 when the dataset has no fixation events
  let has_samples = row[unit::EPOCHS] > 0;
}
```

An epoch belongs to one unit at most: the unit that is the epoch's first anchor, or the nearest event of the unit
kind above that anchor. Fixation epochs belong to the word the fixation is on. Trial epochs with trial units
belong to themselves.

`View::masks` refuses epochs that were made over another dataset, before any work
(`crates/the-view/src/masks/read.rs`, `View::masks`).

## The NaN scan

Finding NaN means reading every sample. That is the one cost here that grows with the size of the data. So it is
done once, and stored as [NaN runs](../glossary.md#nan-runs).

A run is "from this element, this many elements are NaN". An element is one value of a part file, counted
row-major: `row * channels + channel`.

```rust,ignore
let nan = view.nan("eeg")?;

// The runs that overlap elements 0..1000 of part 0 of the recording at position 0 of the index.
let runs = nan.overlapping(0, 0, 0, 1000);
```

After the scan, no view reads samples to ask about NaN. It does a binary search in the runs.

### Two levels of artifact

```mermaid
flowchart LR
  p1["large recording<br/>part files, 64 MiB or more"] -->|"scan"| r1["view.nan_recording"]
  p2["large recording<br/>part files, 64 MiB or more"] -->|"scan"| r2["view.nan_recording"]
  p3["small recording<br/>part files"] -->|"scan"| d
  r1 --> d["view.nan<br/>(dataset, stream)"]
  r2 --> d
  d --> m["view.masks"]
```

A recording gets a `view.nan_recording` artifact of its own only when its part files in the stream hold 64 MiB or
more (`OWN_SCAN_BYTES` in `crates/the-view/src/nan_runs/scan.rs`). A smaller recording is scanned straight into
`view.nan`. Publishing an artifact costs more than reading so few bytes again.

| Level                | Keyed on                                                     | Holds                                             |
| -------------------- | ------------------------------------------------------------ | ------------------------------------------------- |
| `view.nan_recording` | the content hashes of one stream's part files, in part order | one large recording's runs                        |
| `view.nan`           | the stream's name and every recording's part hashes          | every recording's runs, end to end in index order |

The two levels are described on `Nan` in `crates/the-view/src/nan_runs/read.rs`. `view.nan` holds the same bytes
under the same key, whichever recordings have an artifact of their own.

A large recording's runs are keyed on its sample files alone. So, for the large recordings:

- A build that was stopped half way finds every recording it had finished.
- A dataset built again reads only the recordings whose samples changed.
- A recording that was lowered again with the same samples is not read again.

A small recording is read again whenever `view.nan` has to be built again.

Both keys are computed from the store's manifests. No file is hashed or opened to find out that nothing is to do.

### How one recording is scanned

Each part file is cut into ranges of 16 MiB. Each range is read once, in order, through a 1 MiB buffer. Ranges are
scanned on all cores, so one large part still uses every core. A run that ends on the last element of one range
and goes on in the next is joined into one run.

| Constant         | Value          | Meaning                                                       |
| ---------------- | -------------- | ------------------------------------------------------------- |
| `BUFFER_BYTES`   | 1 MiB          | bytes read from a part file at a time, per thread             |
| `RANGE_BYTES`    | 16 MiB         | bytes of a part one job scans                                 |
| `BLOCK`          | 1,024 elements | elements tested at once before a block is walked              |
| `OWN_SCAN_BYTES` | 64 MiB         | bytes of part files from which a recording's runs are its own |

All four are in `crates/the-view/src/nan_runs/scan.rs`. The runs are the same for any range size and any number
of threads.

On a cold build the recordings are scanned side by side. There is one exception. When `View::nan` is called from
inside a store producer, the recordings are scanned one at a time. That avoids two builds each waiting for a key
the other holds.

## NaN per epoch

The masks turn the per-part runs into per-epoch runs. They read no sample to do it.

An epoch's elements are its segments' samples laid end to end, row-major. For each epoch the masks hold:

- two counts: its NaN elements and all its elements;
- its NaN runs, as (first element in the epoch, length).

```rust,ignore
use the_view::nan;

let (recording, epoch) = epochs.epoch(0).ok_or("an epoch")?;

let counts = masks.nan_of(&recording, epoch).ok_or("an epoch of these masks")?;
let clean = counts[nan::NAN] == 0;

// The elements to mask when this epoch's segments are laid end to end.
let runs = masks.nan_runs_of(&recording, epoch).ok_or("an epoch of these masks")?;
```

NaN is kept per element, never per channel. A row with NaN on one channel is not a NaN row.

`nan_of` and `nan_runs_of` return `None` when the recording's epochs come from another epochs view than the one the
masks were made over. They never answer for some other epoch.

## From a unit to its epochs, and back

The masks also hold the join between units and epochs, in both directions.

| Call                                | Returns                                                          |
| ----------------------------------- | ---------------------------------------------------------------- |
| `masks.epochs_of(unit)`             | the unit's epochs, as rows of the epochs table, rising           |
| `masks.owner_of(&recording, epoch)` | the unit an epoch belongs to, as a row of `masks.units()`        |
| `masks.owner(row)`                  | the same, for a row of the epochs table                          |
| `masks.units_of(position)`          | the units of one recording, by its position in the dataset index |
| `masks.unit_range(position)`        | the same units, as a range of rows of `masks.units()`            |
| `masks.selected()`                  | each selected recording's position with its units                |

The tables list every recording of the dataset, whatever the view selects. So:

- A unit is named by its row in `masks.units()`.
- An epoch is named by its row in the epochs table. `Epochs::at_row` turns that row back into a recording's epochs
  and an epoch within them ([Epochs](epoch-artifact.md#three-numbers-for-one-epoch)).

`masks.units()` lists the same units in the same order as `Splits::unit_rows` for the same unit kind. That is how a
fold's units become epochs ([Views](README.md#how-the-views-join)).

## The artifacts

There is one `view.masks` artifact per (epochs artifact, unit kind). The file names and column modules are in
`crates/the-view/src/masks/mod.rs`.

| File                     | Shape, dtype       | What it holds                                                   |
| ------------------------ | ------------------ | --------------------------------------------------------------- |
| `units.npy`              | `(units, 4)` i64   | recording, event, fixations beneath (-1: no such mask), epochs  |
| `nan.npy`                | `(epochs, 2)` i64  | per row of the epochs table: NaN elements, all elements         |
| `nan_runs.npy`           | `(runs, 3)` i64    | epoch row, first element, length; sorted                        |
| `owners.npy`             | `(epochs,)` i64    | per row of the epochs table: its unit's row, or -1 for none     |
| `unit_epochs.npy`        | `(owned,)` i64     | epoch rows grouped by unit, rising within a unit                |
| `unit_epoch_offsets.npy` | `(units + 1,)` i64 | unit `u`'s epochs are `unit_epochs[offsets[u]..offsets[u + 1]]` |
| `report.json`            | JSON               | one report per recording, in index order                        |

The six tables are written side by side: each is hashed and written while the others are (`write` in
`crates/the-view/src/masks/build.rs`).

The two NaN artifacts each hold `runs.npy` and `report.json` (`crates/the-view/src/nan_runs/mod.rs`):

| Artifact             | `runs.npy`      | Columns                                |
| -------------------- | --------------- | -------------------------------------- |
| `view.nan_recording` | `(runs, 3)` i64 | part, first element, length            |
| `view.nan`           | `(runs, 4)` i64 | recording, part, first element, length |

Only a recording of 64 MiB or more in the stream has a `view.nan_recording` (see
[two levels of artifact](#two-levels-of-artifact)).

Runs are sorted and never overlap.

## The reports

Each recording gets a `MaskReport` (`crates/the-view/src/masks/mod.rs`, `MaskReport`):

| Field             | Counts                                                                |
| ----------------- | --------------------------------------------------------------------- |
| `units`           | unit events                                                           |
| `fixated`         | units with a fixation beneath them; absent when there is no such mask |
| `with_samples`    | units with at least one epoch                                         |
| `epochs_with_nan` | epochs with at least one NaN element                                  |
| `epochs_all_nan`  | epochs whose every element is NaN                                     |
| `nan`, `elements` | NaN elements and all elements, over the recording's epochs            |

Each recording also gets a `NanReport` for the stream (`crates/the-view/src/nan_runs/mod.rs`, `NanReport`):
whether it has the stream, its elements, its NaN elements and its runs.

To see these numbers for a dataset:

```sh
cargo run -p the --example masks
```
