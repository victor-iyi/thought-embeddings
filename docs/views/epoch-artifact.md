# Views: reading epochs and their artifact

How to read the [epochs](../glossary.md#epoch) a view makes, what each number of an epoch means, and what the view
stores. Read [Views: epochs](epochs.md) first for the spec, the policies, the windows and containment.

- [Reading epochs](#reading-epochs)
- [Word counts](#word-counts)
- [Three numbers for one epoch](#three-numbers-for-one-epoch)
- [The artifact](#the-artifact)
- [The report](#the-report)

## Reading epochs

`View::epochs` returns an `Epochs` (`crates/the-view/src/epochs/open.rs`, `Epochs`). It covers the view's selected
recordings.

| Call                           | Returns                                                                      |
| ------------------------------ | ---------------------------------------------------------------------------- |
| `len()`, `is_empty()`          | the number of epochs over the selected recordings                            |
| `epoch(index)`                 | epoch `index` of the view: its recording's epochs and its number within them |
| `recording(selected)`          | the epochs of the `selected`-th selected recording                           |
| `recordings()`                 | every selected recording's epochs, as a new vector                           |
| `locate(index)`                | epoch `index` as (selected recording, epoch within it)                       |
| `spec()`, `key()`, `outcome()` | the spec, the artifact's key, and whether this call built it                 |

One recording's epochs are a `RecordingEpochs` (`crates/the-view/src/epochs/read.rs`, `RecordingEpochs`):

| Call                         | Returns                                                              |
| ---------------------------- | -------------------------------------------------------------------- |
| `len()`                      | the number of epochs in this recording                               |
| `segments_of(epoch)`         | the segments of one epoch, in order                                  |
| `samples(&segment)`          | one segment's samples: a slice of the mapped part, `rows x channels` |
| `channels()`                 | the stream's channel count                                           |
| `feature(name)`              | the value of a feature for each epoch                                |
| `is_outside(epoch, segment)` | whether a segment is flagged                                         |
| `position()`                 | the recording's position in the dataset index                        |
| `report()`                   | what building this recording's epochs saw                            |
| `word_counts()`, `word_count(epoch)` | the number of words of each epoch's sentence ([below](#word-counts)) |

```rust,ignore
let (recording, epoch) = epochs.epoch(0).ok_or("an epoch")?;

for segment in recording.segments_of(epoch) {
  let samples = recording.samples(segment)?;   // nothing is copied
}
```

`feature` reads a THE-IR feature for each epoch. A feature belongs to one event kind. The value is read at the
event of that kind: the epoch's first anchor, or one of its ancestors. It is NaN where there is no such event or no
value.

## Word counts

`RecordingEpochs::word_count(epoch)` is the number of words of the epoch's sentence
(`crates/the-view/src/epochs/read.rs`, `RecordingEpochs`). `word_counts()` gives them all as a shared slice.

- It finds the epoch's sentence: the group event if that is a sentence, else the nearest sentence above it. Then it
  counts the Word events under that sentence. A fixation epoch grouped by its word has its sentence's count, so a
  fixation reading gets a real length. A trial epoch has no sentence and gets 0.
- 0 means "unknown", not "empty". [Verdict](../verdict/README.md#where-the-readings-come-from) reads it as a reading's
  length and ignores a length of 0.
- It is one pass over the recording's events, on all cores, and the pass is skipped when no epoch has a sentence. The
  result is kept in the epochs' tables, one slot per recording, and shared. Later calls are lookups.

## Three numbers for one epoch

One epoch can be named in three ways. They differ as soon as a view is narrowed or a dataset has more than one
recording.

| Number                     | Counts                                  | Used by                           |
| -------------------------- | --------------------------------------- | --------------------------------- |
| index over the view        | the selected recordings' epochs, from 0 | `Epochs::epoch`, `Epochs::locate` |
| index within its recording | that recording's epochs, from 0         | every `RecordingEpochs` call      |
| row of the epochs table    | every recording of the dataset          | the masks' tables                 |

To convert:

| From                     | To                                               | Call                          |
| ------------------------ | ------------------------------------------------ | ----------------------------- |
| index over the view      | row of the table                                 | `Epochs::row(index)`          |
| index within a recording | row of the table                                 | `RecordingEpochs::row(epoch)` |
| row of the table         | the recording's epochs and the index within them | `Epochs::at_row(row)`         |
| row of the table         | index over the view                              | `Epochs::index_of(row)`       |

`at_row` and `index_of` return `None` for a row of a recording the view does not select.

## The artifact

There is one `view.epochs` artifact per (spec, dataset). It holds the epochs of every recording, whatever a view
selects. The file names and column modules are in `crates/the-view/src/epochs/mod.rs`.

| File             | Shape, dtype          | What it holds                                                     |
| ---------------- | --------------------- | ----------------------------------------------------------------- |
| `epochs.npy`     | `(epochs, 5)` i64     | one row per epoch                                                 |
| `segments.npy`   | `(segments, 5)` i64   | one row per segment                                               |
| `recordings.npy` | `(recordings, 2)` i64 | each recording's first epoch row and its epoch count              |
| `outside.npy`    | `(flagged,)` i64      | the rows of `segments.npy` that are flagged, sorted (`keep` only) |
| `report.json`    | JSON                  | one report per recording, in index order                          |

An epoch row:

| Column | Name        | Meaning                                                     |
| ------ | ----------- | ----------------------------------------------------------- |
| 0      | `recording` | the recording's position in the dataset index               |
| 1      | `group`     | the group event's row in that recording                     |
| 2      | `first`     | the epoch's first row in `segments.npy`                     |
| 3      | `count`     | how many segments it has; more than one only under `concat` |
| 4      | `rows`      | the total rows over its segments                            |

A segment row:

| Column | Name    | Meaning                                      |
| ------ | ------- | -------------------------------------------- |
| 0      | `event` | the anchor event's row in its recording      |
| 1      | `span`  | the span it lies in                          |
| 2      | `part`  | the part file that holds that span           |
| 3      | `start` | the first row, counted from the part's start |
| 4      | `rows`  | the number of rows                           |

A segment is a run of rows of one part. That is why its samples are one slice of a memory map.

Epochs are in (recording, group event) order. A group's segments are in (ordinal, event, span, onset) order. So one
recording's epochs and segments are contiguous in the tables.

## The report

Each recording gets an `EpochReport` (`crates/the-view/src/epochs/spec.rs`, `EpochReport`). It says what the build
saw, kept and refused.

| Field                        | Counts                                                                |
| ---------------------------- | --------------------------------------------------------------------- |
| `has_stream`                 | whether the recording has the stream at all                           |
| `anchors`                    | events of the anchor kind                                             |
| `anchors_with_samples`       | those with at least one extent in the stream                          |
| `groups`                     | distinct group events with samples                                    |
| `epochs`, `segments`, `rows` | what was kept                                                         |
| `refused_window`             | epochs refused because an onset window leaves its span                |
| `outside`                    | anchor extents outside their ancestors', excluded or kept and flagged |
| `unchecked`                  | anchor extents that could not be judged                               |

An anchor with no extent in the stream makes no epoch. It is counted, not dropped silently: it is the difference
between `anchors` and `anchors_with_samples`.

To see these numbers for a dataset:

```sh
cargo run -p the --example epochs
```
