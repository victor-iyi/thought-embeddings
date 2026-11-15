# Views: epochs

An [epoch](../glossary.md#epoch) is the samples of one stream that belong to one event, or to the events under one
parent. It is stored as rows that point into THE-IR. It is never a copy.

This page covers the epochs view of `the-view`. Start with [Views](README.md) for what a view is.

- [The spec](#the-spec)
- [Policies, windows and containment, drawn](#policies-windows-and-containment-drawn)
- [Policies](#policies)
- [Windows](#windows)
- [Containment](#containment)
- [Reading epochs](#reading-epochs)
- [Word counts](#word-counts)
- [Three numbers for one epoch](#three-numbers-for-one-epoch)
- [The artifact](#the-artifact)
- [The report](#the-report)

## The spec

An `Epoch` says what an epoch is (`crates/the-view/src/epochs/spec.rs`, `Epoch`). It has five fields:

| Field         | Meaning                                                          | Default    |
| ------------- | ---------------------------------------------------------------- | ---------- |
| `anchor`      | the event kind whose extents make the epochs, such as `fixation` | you choose |
| `stream`      | the name of the stream the samples come from, such as `eeg`      | you choose |
| `window`      | which rows each anchor gives                                     | `extent`   |
| `policy`      | what to keep when several anchors share a parent                 | `all`      |
| `containment` | what to do with an anchor whose samples lie in another event's   | `exclude`  |

```rust,ignore
use the_ir::EventKind;
use the_view::{Containment, Epoch, Policy};

// Every fixation's own EEG rows: the defaults.
let all = Epoch::new(EventKind::Fixation, "eeg");

// One epoch per fixated word: its longest fixation.
let largest = Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest);

// A fixed window, from 100 ms before each fixation's first row to 600 ms after it.
let window = Epoch::new(EventKind::Fixation, "eeg").onset(-100_000_000, 600_000_000);

// Keep fixations whose rows lie in another sentence's samples, and flag them.
let kept = Epoch::new(EventKind::Fixation, "eeg").containment(Containment::Keep);

let epochs = view.epochs(&largest)?;
```

Equal specs share one artifact. The spec is part of the artifact's key.

`View::epochs` refuses two things before it does any work (`crates/the-view/src/epochs/open.rs`, `View::epochs`):

- The stream is neural and the dataset lacks the matching capability, such as `neural.fixation` for fixation
  anchors: `ViewError::Unmet`.
- Some selected recordings do not have the stream: `ViewError::NoStream`, with their names.

## Policies, windows and containment, drawn

![Two timelines of EEG rows from a synthetic reading dataset. Top: the word "far" has three fixations of 40, 50 and
50 rows. Policy `all` keeps each as its own epoch, `first` keeps the 40-row one, `largest` keeps the first of the
two 50-row ones, and `concat` keeps all three as one epoch of 140 rows. Bottom: the word "sat" lies at the end of
span 0, which ends at row 650. Window `extent` keeps each fixation's own rows. An `onset` window of 100 ms before to
300 ms after is 200 rows: the first fixation's window is kept, the second's would end at row 660 and is refused. A
fixation of the word "birds" has its rows in span 1 while its own sentence is span 2: containment `exclude` leaves
it out, `keep` keeps it and flags it in
`outside.npy`.](../img/view-epochs.svg)

An epoch is a set of rows picked from the recording. The policy picks which of a word's fixations to keep. The
window picks the rows. Containment decides what happens to a fixation whose rows lie in another sentence's samples.

The figure shows recording 0 of the synthetic `reading` dataset
(`crates/the-view/src/testing/fixtures/reading.rs`, `reading`). Its EEG is sampled at 500 Hz. Every number in it is
checked by a test in `crates/the-view/tests/epochs.rs` or `crates/the-view/tests/masks.rs`.

How to read it:

- Both timelines use the same scale. The top one shows rows 1244 to 1556 of the part. The bottom one shows rows 394
  to 706.
- Each band is one span. In this dataset one span holds one sentence.
- The bracket over a word's fixations shows the group. It is not a row range: words have no extent of their own
  here.
- The refused window and the stray fixation are two separate problems. The window belongs to "the cat sat" and
  would cross the end of span 0 at row 650. The stray fixation's rows are in span 1, and its own sentence is span 2.
  Both happen to touch row 660.

The stray fixation also has a second EEG extent of 30 rows, in a span of its own. It is not drawn. The next
sections say what happens to it.

## Policies

Anchors that share a parent form a group. A word's fixations are one group. The
[policy](../glossary.md#policy) says what a group gives (`crates/the-view/src/epochs/spec.rs`, `Policy`):

| Policy    | A group gives                                                          | The word "far" in the figure    |
| --------- | ---------------------------------------------------------------------- | ------------------------------- |
| `all`     | one epoch per anchor                                                   | 3 epochs: 40, 50, 50 rows       |
| `first`   | one epoch: the anchor with the lowest ordinal                          | 1 epoch of 40 rows              |
| `largest` | one epoch: the anchor with the most rows; on a tie, the lowest ordinal | 1 epoch of 50 rows              |
| `concat`  | one epoch: every anchor's segments, in ordinal order                   | 1 epoch of 3 segments, 140 rows |

An anchor without a parent is a group by itself. The parent, or that lone anchor, is the epoch's
[group event](../glossary.md#group-event).

Under `concat` an epoch has several [segments](../glossary.md#segment-epoch). The view lists them in order. The
consumer lays them end to end.

## Windows

The [window](../glossary.md#window) says which rows an anchor gives (`Window` in the same file):

| Window                       | Rows                                                             | Length                                |
| ---------------------------- | ---------------------------------------------------------------- | ------------------------------------- |
| `extent`                     | the anchor's own extent, as the source recorded it               | varies per anchor                     |
| `onset { start_ns, end_ns }` | a fixed window around the first row of the anchor's first extent | the same for every anchor at one rate |

An onset window is given in nanoseconds from the onset. A negative start lies before the onset. The end is
exclusive. The window is turned into rows at the stream's rate, rounded to the nearest row (`rows_at` in the same
file). At 500 Hz, -100 ms to +300 ms is 50 rows before the onset and 150 after: 200 rows.

Three things can go wrong with an onset window:

| Case                                                                 | What happens                                          |
| -------------------------------------------------------------------- | ----------------------------------------------------- |
| the window would leave the anchor's span                             | that epoch is refused and counted in `refused_window` |
| the window holds no row at the stream's rate                         | the whole call fails with `ViewError::Request`        |
| the recording is `epoched` and the window leaves the released window | the whole call fails with `ViewError::Request`        |

A span is a run of rows with no gap. Rows past its end belong to another moment, so a window is never allowed to
cross it.

The policy chooses first. If the chosen anchor's window is then refused, the whole epoch is refused. The view does
not fall back to another anchor of the group.

## Containment

Some sources store an event's samples where another event's samples are. In ZuCo, for example, a fixation's EEG can
sit in a neighbouring sentence's buffer
([ZuCo L2](../datasets/zuco/l2.md#where-a-fixations-eeg-lives)). Pairing those rows with the fixation's own
sentence would mislabel them.

So the view judges each anchor extent against its ancestors (`crates/the-view/src/epochs/placement.rs`,
`Placement`):

| Verdict   | When                                                                                                                                                       |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| inside    | an ancestor has an extent in the same span, and it contains the anchor's extent                                                                            |
| outside   | an ancestor has an extent in the same span that does not contain it; or no ancestor has one there and another event of an ancestor's kind holds those rows |
| unchecked | no ancestor's extent shares the span, and no extent of an ancestor's kind overlaps it                                                                      |

[Containment](../glossary.md#containment) says what to do with an anchor that has an outside extent (`Containment` in
`crates/the-view/src/epochs/spec.rs`):

| Containment | What happens                                                                 |
| ----------- | ---------------------------------------------------------------------------- |
| `exclude`   | the anchor is left out, with all its extents, before the policy chooses      |
| `keep`      | the anchor is kept, and every one of its segments is listed in `outside.npy` |

Either way the report counts the extent. An unchecked extent does not, by itself, take its anchor out.

The stray fixation of the figure has two extents. The first, 40 rows in span 1, is outside. The second, 30 rows in
a span of its own, is unchecked. An anchor goes whole. Under `exclude` both extents are left out. Under `keep` both
segments are listed in `outside.npy`.

To ask whether a kept segment is flagged:

```rust,ignore
let recording = kept.recording(0).ok_or("a recording")?;
let flagged = recording.is_outside(epoch, 0);   // segment 0 of this recording's epoch `epoch`
```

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
