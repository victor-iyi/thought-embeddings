# Views: epochs

An [epoch](../glossary.md#epoch) is the samples of one stream that belong to one event, or to the events under one
parent. It is stored as rows that point into THE-IR. It is never a copy.

This page covers the epochs view of `the-view`. Start with [Views](README.md) for what a view is. Reading the epochs
back and the stored artifact are on [Reading epochs and their artifact](epoch-artifact.md).

- [The spec](#the-spec)
- [Policies, windows and containment, drawn](#policies-windows-and-containment-drawn)
- [Policies](#policies)
- [Windows](#windows)
- [Containment](#containment)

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

- Both timelines use the same scale. The top one shows rows 1244 to 1556 of the part. The bottom one shows rows 394 to 706.
- Each band is one span. In this dataset one span holds one sentence.
- The bracket over a word's fixations shows the group. It is not a row range: words have no extent of their own here.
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
